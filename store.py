"""Persistent SQLite index with incremental re-indexing and filtered search."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from importer import chunk_text, discover, load_file, sentences
from notes import words

MODES = ("semantic", "bm25", "keyword")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, source TEXT NOT NULL, file TEXT NOT NULL, doc_id TEXT NOT NULL,
    title TEXT NOT NULL, tags TEXT NOT NULL, metadata TEXT NOT NULL, hash TEXT NOT NULL,
    UNIQUE (source, doc_id));
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, document INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER, text TEXT NOT NULL, vector BLOB NOT NULL);
"""


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    errors: dict[str, str] = field(default_factory=dict)

    def summary(self) -> str:
        return (f"added {len(self.added)}, updated {len(self.updated)}, removed {len(self.removed)}, "
                f"unchanged {self.unchanged}, errors {len(self.errors)}")


@dataclass(frozen=True)
class Result:
    doc_id: str
    title: str
    tags: list[str]
    metadata: dict
    score: float
    page: int | None
    excerpt: str


class NoteIndex:
    def __init__(self, db_path: Path | str, encoder):
        self.path = str(db_path)
        self.encoder = encoder
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = None
        try:
            self.db = sqlite3.connect(self.path, check_same_thread=False)
            self.db.execute("PRAGMA foreign_keys = ON")
            self.db.executescript(SCHEMA)
            self.reembedded = self._check_encoder()
        except BaseException as exc:
            if self.db is not None:  # do not keep the file locked after a failed open
                self.db.close()
            if isinstance(exc, sqlite3.DatabaseError):
                raise ValueError(f"Not a usable index file: {Path(self.path).name} ({exc})") from exc
            raise

    def close(self) -> None:
        self.db.close()

    def _embed(self, texts: list[str]) -> list[bytes]:
        matrix = np.asarray(self.encoder.encode(texts), dtype=np.float32)
        if matrix.ndim != 2 or len(matrix) != len(texts) or not np.isfinite(matrix).all():
            raise ValueError("Encoder returned an invalid batch")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return [row.tobytes() for row in matrix / np.where(norms == 0, 1, norms)]

    @staticmethod
    def _embedding_text(title: str, tags: list[str], chunk: str) -> str:
        return f"{title}. {' '.join(tags)}. {chunk}"

    def _check_encoder(self) -> int:
        """Re-embed stored chunks if the index was built with a different encoder."""
        row = self.db.execute("SELECT value FROM meta WHERE key = 'encoder'").fetchone()
        if row and row[0] == self.encoder.name:
            return 0
        rows = self.db.execute("SELECT c.id, d.title, d.tags, c.text FROM chunks c "
                               "JOIN documents d ON d.id = c.document").fetchall()
        with self.db:
            if rows:
                vectors = self._embed([self._embedding_text(t, json.loads(g), x) for _, t, g, x in rows])
                self.db.executemany("UPDATE chunks SET vector = ? WHERE id = ?",
                                    [(v, r[0]) for v, r in zip(vectors, rows)])
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('encoder', ?)", (self.encoder.name,))
        return len(rows)

    def sync(self, root: Path | str) -> SyncReport:
        """Make the index match a file or directory; only changed documents are re-embedded."""
        root = Path(root)
        files = discover(root)
        source = root.resolve().as_posix()
        report = SyncReport()
        existing = {doc_id: (row_id, digest, file) for row_id, doc_id, digest, file in self.db.execute(
            "SELECT id, doc_id, hash, file FROM documents WHERE source = ?", (source,))}
        seen: set[str] = set()
        failed_files: set[str] = set()
        with self.db:  # one transaction: an embedding failure leaves the index untouched
            for path, relative in files:
                try:
                    documents = load_file(path, relative)
                except (ValueError, OSError) as exc:
                    report.errors[relative] = str(exc)
                    failed_files.add(relative)
                    continue
                for document in documents:
                    if document.doc_id in seen:
                        report.errors[relative] = f"duplicate document ID skipped: {document.doc_id}"
                        continue
                    seen.add(document.doc_id)
                    previous = existing.get(document.doc_id)
                    if previous and previous[1] == document.content_hash:
                        report.unchanged += 1
                        continue
                    pieces = [(page, chunk) for page, text in document.sections for chunk in chunk_text(text)]
                    vectors = self._embed([self._embedding_text(document.title, document.tags, c)
                                           for _, c in pieces])
                    if previous:
                        self.db.execute("DELETE FROM documents WHERE id = ?", (previous[0],))
                    cursor = self.db.execute(
                        "INSERT INTO documents (source, file, doc_id, title, tags, metadata, hash) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (source, relative, document.doc_id, document.title, json.dumps(document.tags),
                         json.dumps(document.metadata), document.content_hash))
                    self.db.executemany(
                        "INSERT INTO chunks (document, page, text, vector) VALUES (?, ?, ?, ?)",
                        [(cursor.lastrowid, page, chunk, v) for (page, chunk), v in zip(pieces, vectors)])
                    (report.updated if previous else report.added).append(document.doc_id)
            for doc_id, (row_id, _, file) in existing.items():
                # Keep the last good copy of anything whose file currently fails to parse.
                if doc_id not in seen and file not in failed_files:
                    self.db.execute("DELETE FROM documents WHERE id = ?", (row_id,))
                    report.removed.append(doc_id)
        return report

    def stats(self) -> dict:
        documents, = self.db.execute("SELECT COUNT(*) FROM documents").fetchone()
        chunks, = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()
        tags = Counter(t for (g,) in self.db.execute("SELECT tags FROM documents") for t in json.loads(g))
        return {"documents": documents, "chunks": chunks, "encoder": self.encoder.name,
                "tags": dict(sorted(tags.items()))}

    def _candidates(self, tags: list[str], where: dict[str, str]) -> dict[int, tuple]:
        wanted = {t.casefold() for t in tags}
        documents = {}
        with closing(self.db.execute("SELECT id, doc_id, title, tags, metadata FROM documents")) as rows:
            for row_id, doc_id, title, tag_json, meta_json in rows:
                doc_tags, metadata = json.loads(tag_json), json.loads(meta_json)
                if not wanted <= {t.casefold() for t in doc_tags}:
                    continue
                if any(str(metadata.get(k.lower(), "")).casefold() != v.casefold() for k, v in where.items()):
                    continue
                documents[row_id] = (doc_id, title, doc_tags, metadata)
        return documents

    def search(self, query: str, k: int = 5, tags: list[str] | None = None,
               where: dict[str, str] | None = None, mode: str = "semantic",
               min_score: float | None = None, excerpts: bool = True) -> list[Result]:
        """Rank documents by their best chunk. All tags and metadata pairs must match."""
        if k < 1 or mode not in MODES:
            raise ValueError("k must be >= 1 and mode one of " + ", ".join(MODES))
        terms = set(words(query))
        if not query.strip() or (mode != "semantic" and not terms):
            return []
        documents = self._candidates(tags or [], where or {})
        rows = [r for r in self.db.execute("SELECT document, page, text, vector FROM chunks ORDER BY id")]
        if not documents or not rows:
            return []
        query_vector = None
        if mode == "semantic":
            query_vector = np.frombuffer(self._embed([query])[0], dtype=np.float32)
            scores = np.stack([np.frombuffer(r[3], dtype=np.float32) for r in rows]) @ query_vector
        else:
            scores = self._lexical_scores(terms, rows, mode)
        best: dict[int, tuple[float, int | None, str]] = {}
        for (document, page, text, _), score in zip(rows, scores):
            score = float(score)
            if document not in documents or (mode != "semantic" and score <= 0):
                continue
            if document not in best or score > best[document][0]:
                best[document] = (score, page, text)
        ranked = sorted(best, key=lambda d: (-best[d][0], documents[d][0]))
        results = []
        for document in ranked[:k]:
            score, page, text = best[document]
            if min_score is not None and score < min_score:
                break
            doc_id, title, doc_tags, metadata = documents[document]
            excerpt = self._excerpt(text, terms, query_vector) if excerpts else ""
            results.append(Result(doc_id, title, doc_tags, metadata, round(score, 4), page, excerpt))
        return results

    def _lexical_scores(self, terms: set[str], rows: list, mode: str) -> list[float]:
        headers = {r[0]: f"{r[1]} {' '.join(json.loads(r[2]))}"
                   for r in self.db.execute("SELECT id, title, tags FROM documents")}
        counts = [Counter(words(f"{headers[r[0]]} {r[2]}")) for r in rows]
        if mode == "keyword":  # fraction of query words present
            return [len(terms & c.keys()) / len(terms) for c in counts]
        k1, b = 1.2, 0.75
        average = sum(sum(c.values()) for c in counts) / len(counts) or 1
        frequency = Counter(w for c in counts for w in c)
        idf = {w: math.log(1 + (len(counts) - n + 0.5) / (n + 0.5)) for w, n in frequency.items()}
        return [sum(idf.get(w, 0) * c[w] * (k1 + 1) / (c[w] + k1 * (1 - b + b * sum(c.values()) / average))
                    for w in sorted(terms) if c[w]) for c in counts]

    def _excerpt(self, chunk: str, terms: set[str], query_vector) -> str:
        """The single sentence of the best chunk closest to the query."""
        options = [s for s in sentences(chunk) if not s.startswith("#")] or [chunk]
        if len(options) == 1:
            best = options[0]
        elif query_vector is not None:
            matrix = np.stack([np.frombuffer(v, dtype=np.float32) for v in self._embed(options)])
            best = options[int(np.argmax(matrix @ query_vector))]
        else:
            best = max(options, key=lambda s: len(terms & set(words(s))))
        return best if len(best) <= 320 else best[:317] + "..."
