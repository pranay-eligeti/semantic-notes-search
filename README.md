# 05 | Local notes semantic search

A small standalone Python CLI for searching and adding local notes. Compare exact-word retrieval with vector similarity without needing a vector database. The default demo uses a **lexical hash vector baseline**, not a trained semantic model; an optional local learned embedding backend enables real semantic retrieval. The bundled notes are original fictional study examples, not scraped or employer material.

## Architecture

```mermaid
flowchart LR
    A["Add note (custom file only)"] --> J["Local JSON notes"]
    J --> P["Title + tags + body"]
    P --> I["Lazy in-memory embeddings"]
    P --> W["Token sets"]
    Q["Text query + optional tag"] --> V["Query vector + cosine scan"]
    Q --> K["Exact word coverage"]
    I --> V
    W --> K
    V --> R["Filter / positive score ranking / top-k"]
    K --> R
    R --> H["Note ID, score, title, tags, body"]
    G["12 authored query-to-note judgments"] --> M["Hit@k and MRR"]
    R --> M
```

Notes have stable IDs, titles, tags and bodies. Search supports exact case-insensitive tag filtering, positive-score ranking, deterministic ID tie-breaks, and adjustable top-k. Candidate tags are filtered before the result limit. The vector path embeds all notes once per process on first use, embeds each query, then scans normalized vectors by dot product (cosine). Exact-word mode uses the fraction of unique query terms found in the note and never invokes a model. Offline hashing uses signed stable word and character-trigram features in 2,048 dimensions. The optional Ollama API returns learned embeddings instead.

## Setup and run

From this directory on Windows PowerShell. Tested Python 3.14.6; standard library only, no dependency install or requirements file needed.

```powershell
python --version
python -B notes.py list
python -B notes.py search "Prevent charging someone twice after a repeated submission" --tag backend --top-k 2
python -B notes.py search "idempotency key" --mode keyword --top-k 1
python -B notes.py eval
python -B -m unittest discover -s tests -v
```

To use your own local JSON file, pass `--notes` before the subcommand. This creates a new file or appends to an existing one; repeated IDs are rejected. The bundled sample is read-only via the add command.

```powershell
python -B notes.py --notes my-notes.json add X01 "Failure testing" "Inject a timeout and check rollback." --tag testing
python -B notes.py --notes my-notes.json search "timeout" --top-k 1
python -B notes.py --notes my-notes.json list
```

Write paths are explicitly chosen by the caller; the parent directory must exist. Notes are saved as JSON via same-directory temporary file + atomic replacement. Single-user only: no locking or concurrent-write guarantees. Tests exercise persistence in an isolated temporary directory inside the project, without mutating the sample.

### Optional real learned embeddings

Install Ollama separately, start its loopback server (e.g. `ollama serve` if not already running) and explicitly download a model. The default demo does not require this.

```powershell
ollama pull nomic-embed-text
python -B notes.py --embed-model nomic-embed-text search "Prevent duplicate payments" --top-k 3
python -B notes.py --embed-model nomic-embed-text eval
```

The stdlib client sends text only to 127.0.0.1:11434/api/embed without proxies. Missing/unavailable model returns a clear nonzero error, without secretly substituting hashes. Actual vector quality depends on the selected model. No model was downloaded or invoked in this build: Ollama executable was present but the local port was unreachable. The HTTP contract was checked using a mocked response, not model inference.

## Actual offline results (Python 3.14.6)

12 authored technical study notes, 12 manually assigned query-to-gold-note judgments written before implementing search. `python -B notes.py eval` produced:

| Mode | Hit@1 | Hit@3 | MRR |
| --- | ---: | ---: | ---: |
| Exact word coverage | 0.833 (10/12) | 1.000 (12/12) | 0.917 |
| Offline hashed vectors | 0.917 (11/12) | 1.000 (12/12) | 0.958 |

Hit@k is the proportion with the single relevant note in the top k (equivalent to recall@k here). MRR averages reciprocal gold-note ranks with zero for missing notes. Evaluation compares full rankings on the same data, not a test of generation. Helpful small improvement, but authored smoke judgments are not held-out data or real semantic-model performance.

A specific counterexample demonstrates why the hashes are not semantic: searching "prevent duplicate charges after a retry" with tag backend ranked N01 (retry transient failures, 0.317) above N03 (duplicate payments, 0.162). Similar word forms can dominate intended meaning. The 12 labeled queries show encouraging lexical behavior, not a production claim.

## Actual test evidence

Executed `python -B -m unittest discover -s tests -v`: **13 tests passed** (0.584 s in one captured run). Covers fixture validity, Unicode tokenization, stable normalized vectors and dimension mismatch, ranking, tag filters, keyword-only lazy behavior, tie-breaking, empty inputs, local persistence, duplicate rejection, read-only sample, mocked model HTTP request/response, evaluation bounds, and CLI.

Captured search demo:

```text
Mode: offline hashed word/trigram vectors (not semantic embeddings)
N03 | 0.346 | Avoid duplicate payment operations [backend, reliability]
  A client-generated idempotency key identifies a logical operation. Store the key and original response atomically so a repeated submission returns the existing result instead of charging twice.
N01 | 0.075 | Retry only transient failures [backend, reliability]
  For HTTP 429 and 503 responses, retry with capped exponential backoff and jitter. Honor Retry-After when present. A validation error should fail immediately. Retrying a non-idempotent write can create duplicates.
```

`python -B notes.py search "unmatchedzz" --mode keyword` returned "No positive-score matches."

## Cost, tradeoffs and limitations

- Offline costs $0 in API charges, no network, no packages and no database server. Local learned models are optional: model downloads require internet and storage; inference consumes memory, compute, energy and time. No real-model latency, quality or resource benchmark was run.
- Exact cosine search is O(Nd) with O(Nd) in-memory vector storage and O(N log N) full sorting of candidate scores. The CLI rebuilds vectors each invocation; multiple queries in one process reuse them. Perfectly adequate for the 12-note demo; at scale cache embeddings with model/version and content hashes, profile batching, and consider ANN or a persisted index. Exact word coverage is cheap and useful for jargon.
- The hash baseline captures word/subword overlap, not synonyms or deep semantics. Collisions may surface unrelated notes; cosine is not calibrated confidence. Positive score filtering is not a relevance guarantee. The text tokenizer is Unicode-aware but stopwords are English.
- Whole-note indexing lacks chunking, stemming, multilingual tuning, rerankers, highlighting and model-specific query prefixes. Short notes fit the MVP; long notes can dilute relevance or exceed model context. No per-user access control, encryption, UI, synchronization or parallel writers. Keep inputs non-sensitive and choose trusted local models. A larger independent evaluation set is the next meaningful improvement.

## 30-second interview demo

1. Run the filtered duplicate-payment search above; N03 appears first with its body and score, followed by N01.
2. Run the equivalent keyword command and `eval` to compare both approaches on the 12 authored judgments.
3. Explain that local Ollama swaps a learned encoder into the same cosine pipeline, no hosted API or vector DB. Show the counterexample to demonstrate honest evaluation and the reason to test learned embeddings.

Files: `notes.py` (CLI + indexing + persistence), `data/notes.json`, `data/queries.json`, `tests/test_notes.py`, and this README. Runs independently of all other portfolio projects.
