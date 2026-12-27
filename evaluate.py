"""Compare keyword, BM25, hashed-vector and MiniLM search on labelled queries.

    python evaluate.py   -> results/retrieval.json
"""
from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time

from embedder import MiniLMVectors
from notes import HashVectors, words
from store import NoteIndex

ROOT = Path(__file__).resolve().parent
QUERY_SETS = {"original": "queries.json", "paraphrase": "paraphrase_queries.json"}
SYSTEMS = {"keyword coverage": ("hash", "keyword"), "BM25": ("hash", "bm25"),
           "hashed vectors (not semantic)": ("hash", "semantic"), "MiniLM semantic": ("minilm", "semantic")}


def metrics(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {**{f"recall@{k}": sum(r is not None and r <= k for r in ranks) / n for k in (1, 3, 5)},
            "mrr": sum(1 / r for r in ranks if r) / n, "queries": n}


def build_index(db: Path | str, encoder) -> NoteIndex:
    index = NoteIndex(db, encoder)
    for source in (ROOT / "data" / "notes.json", ROOT / "data" / "corpus"):
        report = index.sync(source)
        if report.errors:
            raise ValueError(f"Corpus import errors: {report.errors}")
    return index


def lexical_overlap(index: NoteIndex, query: str, gold: str) -> float:
    """Share of the query's content words that also occur in the gold note."""
    title, tags, row_id = index.db.execute("SELECT title, tags, id FROM documents WHERE doc_id = ?", (gold,)).fetchone()
    text = " ".join(r[0] for r in index.db.execute("SELECT text FROM chunks WHERE document = ?", (row_id,)))
    terms = set(words(query))
    return len(terms & set(words(f"{title} {' '.join(json.loads(tags))} {text}"))) / len(terms)


def main() -> None:
    sets = {name: json.loads((ROOT / "data" / f).read_text(encoding="utf-8")) for name, f in QUERY_SETS.items()}
    with tempfile.TemporaryDirectory() as directory:
        start = time.perf_counter()
        minilm = build_index(Path(directory) / "minilm.db", MiniLMVectors())
        build_seconds = time.perf_counter() - start
        indexes = {"minilm": minilm, "hash": build_index(Path(directory) / "hash.db", HashVectors())}
        stats = minilm.stats()
        k = stats["documents"]
        results, per_query, latency = {}, [], {}
        for name, (backend, mode) in SYSTEMS.items():
            all_ranks, results[name], timings = [], {}, []
            for set_name, cases in sets.items():
                ranks = []
                for case in cases:
                    begin = time.perf_counter()
                    hits = indexes[backend].search(case["query"], k=k, mode=mode, excerpts=False)
                    timings.append((time.perf_counter() - begin) * 1000)
                    ids = [h.doc_id for h in hits]
                    ranks.append(ids.index(case["gold"]) + 1 if case["gold"] in ids else None)
                results[name][set_name] = metrics(ranks)
                all_ranks += ranks
            results[name]["all"] = metrics(all_ranks)
            latency[name] = round(statistics.median(timings), 2)
        for set_name, cases in sets.items():
            for case in cases:
                row = {"set": set_name, **case,
                       "query_word_overlap_with_gold": round(lexical_overlap(minilm, case["query"], case["gold"]), 3)}
                for name, (backend, mode) in SYSTEMS.items():
                    ids = [h.doc_id for h in indexes[backend].search(case["query"], k=k, mode=mode, excerpts=False)]
                    row[name] = {"gold_rank": ids.index(case["gold"]) + 1 if case["gold"] in ids else None,
                                 "top": ids[0] if ids else None}
                per_query.append(row)
        # Incremental re-index cost when nothing changed.
        begin = time.perf_counter()
        unchanged = minilm.sync(ROOT / "data" / "corpus")
        resync_ms = (time.perf_counter() - begin) * 1000
        for index in indexes.values():
            index.close()
    overlap = {name: round(statistics.mean(r["query_word_overlap_with_gold"] for r in per_query if r["set"] == name), 3)
               for name in sets}
    payload = {
        "command": "python evaluate.py",
        "environment": {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "python": platform.python_version(), "os": platform.system(), "cpu_count": os.cpu_count(),
                        "torch_threads": os.getenv("NOTES_TORCH_THREADS") or "torch default",
                        "packages": {p: version(p) for p in ("torch", "sentence-transformers", "numpy")},
                        "note": "Developer laptop that was also running other work; latencies are indicative only."},
        "encoder": stats["encoder"],
        "corpus": {"documents": stats["documents"], "chunks": stats["chunks"], "authored": True},
        "parameters_tuned_on_these_queries": False,
        "mean_query_word_overlap_with_gold": overlap,
        "metrics": results, "median_search_ms": latency,
        "index_build_seconds": round(build_seconds, 2),
        "unchanged_resync": {"ms": round(resync_ms, 1), "summary": unchanged.summary()},
        "per_query": per_query}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "retrieval.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                     encoding="utf-8", newline="\n")
    print(f"{stats['documents']} documents, {stats['chunks']} chunks | word overlap {overlap}")
    print(f"{'system':<31} {'set':<11} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>6}")
    for name, sets_ in results.items():
        for set_name, m in sets_.items():
            print(f"{name:<31} {set_name:<11} {m['recall@1']:6.3f} {m['recall@3']:6.3f} "
                  f"{m['recall@5']:6.3f} {m['mrr']:6.3f}")
    print("median search ms:", latency, "| unchanged resync:", payload["unchanged_resync"])


if __name__ == "__main__":
    main()
