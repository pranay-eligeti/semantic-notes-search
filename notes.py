"""Search your local notes by vector similarity or exact word coverage."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from urllib.request import Request, ProxyHandler, build_opener

DATA = Path(__file__).resolve().parent / "data"
SAMPLE = DATA / "notes.json"
STOP = frozenset("a an the is are of to in on at for by from and or it its my i you your as with when how what why does do can should be that this using after before".split())


@dataclass(frozen=True)
class Note:
    id: str
    title: str
    tags: list[str]
    body: str

    @property
    def text(self) -> str:
        return f"{self.title} {' '.join(self.tags)} {self.body}"


@dataclass(frozen=True)
class Hit:
    note: Note
    score: float


def words(text: str) -> list[str]:
    return [t for t in re.findall(r"[^\W_]+", text.casefold()) if t not in STOP]


def load_notes(path: Path) -> list[Note]:
    notes = [Note(**row) for row in json.loads(path.read_text(encoding="utf-8"))]
    if len({n.id for n in notes}) != len(notes):
        raise ValueError("Duplicate note IDs")
    for n in notes:
        if not n.id.strip() or not n.title.strip() or not n.body.strip():
            raise ValueError("Each note must have an ID, title and body")
        if not isinstance(n.tags, list) or any(not isinstance(t, str) or not t.strip() for t in n.tags):
            raise ValueError("Tags must be a list of nonempty strings")
    return notes


def append_note(path: Path, note: Note) -> None:
    """Atomically replace a user-selected JSON file; intended for single-user CLI."""
    if path.resolve() == SAMPLE.resolve():
        raise ValueError("Sample notes are read-only; pass --notes for your own file")
    notes = load_notes(path) if path.exists() else []
    if note.id in {n.id for n in notes}:
        raise ValueError(f"Note ID already exists: {note.id}")
    if not note.id.strip() or not note.title.strip() or not note.body.strip() or any(not tag.strip() for tag in note.tags):
        raise ValueError("ID, title, body and supplied tags cannot be blank")
    # Atomic replacement protects against interrupted writes, not concurrent writers.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False, suffix=".tmp") as handle:
            temporary = Path(handle.name)
            json.dump([asdict(n) for n in notes + [note]], handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def normalized(vector: list[float]) -> list[float]:
    if not all(math.isfinite(x) for x in vector):
        raise ValueError("Non-finite embedding")
    norm = math.sqrt(sum(x*x for x in vector))
    return [x/norm for x in vector] if norm else vector


class HashVectors:
    """Transparent lexical approximation; no trained semantic model."""
    name = "offline hashed word/trigram vectors (not semantic embeddings)"
    dims = 2048

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dims
            for word, count in Counter(words(text)).items():
                padded = "^" + word + "$"
                grams = [padded[i:i+3] for i in range(len(padded)-2)]
                for feature, weight in [("w:" + word, 2.0)] + [("g:" + g, 1/math.sqrt(len(grams))) for g in grams]:
                    digest = hashlib.blake2s(feature.encode(), digest_size=8).digest()
                    idx = int.from_bytes(digest[:4], "little") % self.dims
                    vec[idx] += (1 if digest[4] % 2 else -1) * weight * (1 + math.log(count))
            vectors.append(normalized(vec))
        return vectors


class LocalVectors:
    def __init__(self, model: str):
        self.model = model
        self.name = f"Ollama learned embeddings: {model}"

    def encode(self, texts: list[str]) -> list[list[float]]:
        request = Request("http://127.0.0.1:11434/api/embed",
                          data=json.dumps({"model": self.model, "input": texts}).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with build_opener(ProxyHandler({})).open(request, timeout=120) as response:
                vectors = json.load(response).get("embeddings")
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Local Ollama unavailable: {exc}. Start it and pull the model.") from exc
        if not isinstance(vectors, list) or len(vectors) != len(texts) or not vectors:
            raise ValueError("Invalid embedding batch")
        if not vectors[0] or any(len(v) != len(vectors[0]) for v in vectors):
            raise ValueError("Inconsistent embedding dimensions")
        return [normalized([float(x) for x in v]) for v in vectors]


def cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Vector dimension mismatch")
    return sum(a*b for a, b in zip(left, right))


class SearchIndex:
    def __init__(self, notes: list[Note], encoder=None):
        self.notes = notes
        self.encoder = encoder if encoder is not None else HashVectors()
        self.terms = {n.id: set(words(n.text)) for n in notes}
        self._vectors = None  # built lazily; keyword mode never calls the embedder

    def search(self, query: str, k: int = 5, tag: str | None = None, mode: str = "vector") -> list[Hit]:
        if k < 1 or mode not in {"vector", "keyword"}:
            raise ValueError("Invalid top-k or search mode")
        terms = set(words(query))
        if not terms:
            return []
        candidates = [n for n in self.notes if tag is None or tag.casefold() in {t.casefold() for t in n.tags}]
        if not candidates:
            return []
        if mode == "keyword":
            scores = {n.id: len(terms & self.terms[n.id])/len(terms) for n in candidates}
        else:
            if self._vectors is None:
                self._vectors = dict(zip((n.id for n in self.notes),
                                         self.encoder.encode([n.text for n in self.notes]), strict=True))
            query_vector = self.encoder.encode([query])[0]
            scores = {n.id: cosine(query_vector, self._vectors[n.id]) for n in candidates}
        hits = [Hit(n, scores[n.id]) for n in candidates if scores[n.id] > 0]
        return sorted(hits, key=lambda hit: (-hit.score, hit.note.id))[:k]


def evaluate(index: SearchIndex, cases: list[dict]) -> dict:
    if not cases or any(c["gold"] not in {n.id for n in index.notes} for c in cases):
        raise ValueError("Cases must contain valid gold IDs")
    results = {}
    for mode in ("keyword", "vector"):
        ranks = []
        for case in cases:
            ids = [hit.note.id for hit in index.search(case["query"], k=len(index.notes), mode=mode)]
            ranks.append(ids.index(case["gold"])+1 if case["gold"] in ids else None)
        results[mode] = {"hit@1": sum(r == 1 for r in ranks)/len(ranks),
                         "hit@3": sum(r is not None and r <= 3 for r in ranks)/len(ranks),
                         "mrr": sum(1/r for r in ranks if r is not None)/len(ranks)}
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes", type=Path, default=SAMPLE, help="Path to a local JSON notes file")
    parser.add_argument("--embed-model", help="Optional local Ollama embedding model")
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search")
    search.add_argument("query")
    search.add_argument("--top-k", default=5, type=int)
    search.add_argument("--tag")
    search.add_argument("--mode", choices=["vector", "keyword"], default="vector")
    commands.add_parser("list")
    add = commands.add_parser("add")
    add.add_argument("id")
    add.add_argument("title")
    add.add_argument("body")
    add.add_argument("--tag", action="append", default=[])
    commands.add_parser("eval", help="Evaluate only the bundled notes against authored queries")
    args = parser.parse_args()
    try:
        if args.command == "add":
            append_note(args.notes, Note(args.id, args.title, args.tag, args.body))
            print(f"Saved note {args.id} to {args.notes}")
            return 0
        notes = load_notes(args.notes)
        if args.command == "list":
            for note in notes:
                print(f"{note.id} | {note.title} | {', '.join(note.tags)}")
            return 0
        index = SearchIndex(notes, LocalVectors(args.embed_model) if args.embed_model else HashVectors())
        if args.command == "eval":
            if args.notes.resolve() != SAMPLE.resolve():
                raise ValueError("eval requires the bundled sample notes")
            cases = json.loads((DATA / "queries.json").read_text(encoding="utf-8"))
            print(f"Vector backend: {index.encoder.name}")
            print(f"{len(notes)} notes | {len(cases)} labeled queries")
            print(f"{'mode':<10} {'hit@1':>7} {'hit@3':>7} {'MRR':>7}")
            for mode, scores in evaluate(index, cases).items():
                print(f"{mode:<10} {scores['hit@1']:7.3f} {scores['hit@3']:7.3f} {scores['mrr']:7.3f}")
        else:
            print(f"Mode: {index.encoder.name if args.mode == 'vector' else 'exact word coverage'}")
            hits = index.search(args.query, args.top_k, args.tag, args.mode)
            if not hits:
                print("No positive-score matches.")
            for hit in hits:
                print(f"{hit.note.id} | {hit.score:.3f} | {hit.note.title} [{', '.join(hit.note.tags)}]")
                print(f"  {hit.note.body}")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
