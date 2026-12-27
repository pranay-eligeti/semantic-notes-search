"""Persistent semantic search over a folder of notes.

    python search.py index data/corpus
    python search.py query "how do I stop a tap dripping"
    python search.py query "rollout" --tag reliability --where area=work --mode bm25
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import sys

from notes import HashVectors
from store import MODES, NoteIndex

DEFAULT_DB = Path(__file__).resolve().parent / "runs" / "notes.db"


def make_encoder(backend: str):
    if backend == "hash":
        return HashVectors()
    from embedder import MiniLMVectors

    return MiniLMVectors()


def parse_where(pairs: list[str]) -> dict[str, str]:
    where = {}
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not separator or not key or not value:
            raise ValueError(f"--where expects key=value, got {pair!r}")
        where[key] = value
    return where


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--backend", choices=["minilm", "hash"], default="minilm",
                        help="hash = lexical hashed vectors (not semantic), no model needed")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="add, update and remove to match each path")
    index.add_argument("paths", nargs="+", type=Path)
    query = commands.add_parser("query")
    query.add_argument("text")
    query.add_argument("--top-k", type=int, default=3)
    query.add_argument("--tag", action="append", default=[])
    query.add_argument("--where", action="append", default=[], metavar="KEY=VALUE")
    query.add_argument("--mode", choices=MODES, default="semantic")
    query.add_argument("--json", action="store_true")
    commands.add_parser("stats")
    args = parser.parse_args(argv)
    notes = None
    try:
        where = parse_where(getattr(args, "where", []))
        notes = NoteIndex(args.db, make_encoder(args.backend))
        if notes.reembedded:
            print(f"Encoder changed: re-embedded {notes.reembedded} chunks", file=sys.stderr)
        if args.command == "index":
            for path in args.paths:
                report = notes.sync(path)
                print(f"{path.as_posix()}: {report.summary()}")
                for name, reason in report.errors.items():
                    print(f"  skipped {name}: {reason}", file=sys.stderr)
        elif args.command == "stats":
            print(json.dumps(notes.stats(), indent=2))
        else:
            results = notes.search(args.text, args.top_k, args.tag, where, args.mode)
            if args.json:
                print(json.dumps([asdict(r) for r in results], indent=2))
            elif not results:
                print("No matches. Has anything been indexed (python search.py index PATH)?")
            else:
                print(f"mode: {args.mode} | encoder: {notes.encoder.name}")
                for r in results:
                    page = f" p.{r.page}" if r.page else ""
                    print(f"{r.score:8.3f}  {r.doc_id}{page} - {r.title} [{', '.join(r.tags)}]")
                    print(f"          {r.excerpt}")
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if notes is not None:
            notes.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
