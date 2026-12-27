"""Turn notes and documents (txt, md, json, pdf) into indexable documents."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re

SUFFIXES = {".txt", ".md", ".json", ".pdf"}
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_WORDS = 120  # chunk size, below MiniLM's 256-token limit
OVERLAP_WORDS = 30


@dataclass
class Document:
    doc_id: str
    title: str
    tags: list[str]
    metadata: dict[str, str]
    sections: list[tuple[int | None, str]] = field(default_factory=list)  # (page, text)

    @property
    def content_hash(self) -> str:
        payload = json.dumps([self.title, self.tags, self.metadata, self.sections], ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_tags(value) -> list[str]:
    if isinstance(value, str):
        value = value.strip().strip("[]").split(",")
    if not isinstance(value, list):
        raise ValueError("tags must be a list or a comma-separated string")
    cleaned = (str(t).strip().strip("\"'") for t in value)
    return list(dict.fromkeys(t for t in cleaned if t))


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Read a leading '---' block of simple 'key: value' lines (not full YAML)."""
    match = re.match(r"---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)", text, re.S)
    if not match:
        return {}, text
    fields = {}
    for line in match.group(1).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition(":")
        if not separator or not key.strip():
            raise ValueError(f"Invalid frontmatter line: {line!r}")
        fields[key.strip().lower()] = value.strip().strip("\"'")
    return fields, text[match.end():]


def _from_json(path: Path, raw: str) -> list[Document]:
    try:
        rows = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON ({exc.msg}, line {exc.lineno})") from exc
    except RecursionError as exc:
        raise ValueError("invalid JSON (nested too deeply)") from exc
    if not isinstance(rows, list):
        raise ValueError("JSON must be a list of note objects")
    documents = []
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not all(str(row.get(k, "")).strip() for k in ("id", "title", "body")):
            raise ValueError(f"note {number} needs non-empty id, title and body")
        metadata = row.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"note {number}: metadata must be an object")
        documents.append(Document(str(row["id"]), str(row["title"]), split_tags(row.get("tags", [])),
                                  {str(k).lower(): str(v) for k, v in metadata.items()} | {"type": "json"},
                                  [(None, str(row["body"]))]))
    return documents


def load_file(path: Path, relative: str | None = None) -> list[Document]:
    """Parse one file. Raises ValueError with a readable reason on bad input."""
    path = Path(path)
    suffix = path.suffix.lower()
    relative = relative or path.name
    if suffix not in SUFFIXES:
        raise ValueError("unsupported file type")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("file is too large")
    doc_id = relative[: -len(path.suffix)]
    if suffix == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError

        try:
            reader = PdfReader(path)
            if reader.is_encrypted:
                raise ValueError("encrypted PDF is not supported")
            pages = [(n, (p.extract_text() or "").strip()) for n, p in enumerate(reader.pages, 1)]
        except PyPdfError as exc:
            raise ValueError(f"unreadable PDF ({exc})") from exc
        sections = [(n, text) for n, text in pages if text]
        if not sections:
            raise ValueError("no extractable text (scanned PDFs need OCR, not included)")
        return [Document(doc_id, path.stem, [], {"type": "pdf"}, sections)]
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("not valid UTF-8") from exc
    if suffix == ".json":
        return _from_json(path, raw)
    fields, body = parse_frontmatter(raw)
    if not body.strip():
        raise ValueError("file has no body text")
    heading = re.match(r"\s*#\s+(.+)", body)
    title = fields.pop("title", "") or (heading.group(1).strip() if heading else path.stem)
    tags = split_tags(fields.pop("tags", []))
    return [Document(doc_id, title, tags, fields | {"type": suffix[1:]}, [(None, body.strip())])]


def discover(root: Path) -> list[tuple[Path, str]]:
    """Supported files under root as (path, posix relative name), skipping hidden entries."""
    root = Path(root)
    if root.is_file():
        return [(root, root.name)]
    if not root.is_dir():
        raise ValueError(f"No such file or directory: {root}")
    found = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_file() and path.suffix.lower() in SUFFIXES and not any(p.startswith(".") for p in relative.parts):
            found.append((path, relative.as_posix()))
    return found


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n\s*\n|\n(?=#)", text.strip())
    return [" ".join(p.split()) for p in parts if p.strip()]


def chunk_text(text: str, max_words: int = MAX_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Sentence-aligned chunks of at most max_words with trailing-sentence overlap."""
    if max_words < 1 or not 0 <= overlap < max_words:
        raise ValueError("Require max_words >= 1 and 0 <= overlap < max_words")
    units = []
    for sentence in sentences(text):
        words = sentence.split()
        units.extend(words[i:i + max_words] for i in range(0, len(words), max_words))
    chunks: list[str] = []
    current: list[list[str]] = []
    for unit in units:
        if current and sum(map(len, current)) + len(unit) > max_words:
            chunks.append(" ".join(w for s in current for w in s))
            carry: list[list[str]] = []
            for previous in reversed(current):
                if sum(map(len, carry)) + len(previous) > overlap:
                    break
                carry.insert(0, previous)
            while carry and sum(map(len, carry)) + len(unit) > max_words:
                carry.pop(0)
            current = carry
        current.append(unit)
    if current:
        chunks.append(" ".join(w for s in current for w in s))
    return chunks
