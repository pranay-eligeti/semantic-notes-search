# Semantic notes search

Find a note by what it means, not by the words you happened to write. Point it at a folder of
notes and documents (`.txt`, `.md`, `.json`, `.pdf`), and it keeps a local SQLite index of
MiniLM embeddings, re-embedding only what changed. No server, no API key; text stays on your machine.

**Use case:** "I know I wrote something about that leaking tap" when the note says *dripping faucet*.

```mermaid
flowchart LR
    F["txt / md / json / pdf"] --> I["Importer: frontmatter, tags, metadata, pages"]
    I --> C["Sentence-aligned chunks"]
    C --> H{"Content hash changed?"}
    H -- yes --> E["all-MiniLM-L6-v2"]
    H -- no --> S[("SQLite: documents, chunks, vectors")]
    E --> S
    Q["Query + tag / metadata filters"] --> R["Cosine, BM25 or word coverage"]
    S --> R
    R --> O["Ranked notes + most relevant sentence"]
```

## Setup

Python 3.11. The first semantic run downloads `sentence-transformers/all-MiniLM-L6-v2`
(or set `NOTES_EMBED_MODEL` to a local copy).

```bash
pip install -r requirements.txt
python search.py index data/notes.json data/corpus
python search.py query "water keeps trickling from the spout when it is closed"
python search.py query "rollout" --tag reliability --where area=work
python search.py query "idempotency key" --mode bm25
streamlit run app.py
```

`--backend hash` runs without any model. Those vectors are **hashed lexical features, not
semantic embeddings**; they exist for tests and as a baseline.

## Behaviour worth knowing

- **Incremental re-index:** `index PATH` adds, updates and removes documents to match that path.
  Other indexed paths are left alone. A file that no longer parses is reported and its last good
  copy is kept. A failure during embedding rolls the whole sync back.
- **Encoder changes:** vectors from different encoders are never mixed; stored chunks are re-embedded.
- **Frontmatter:** simple `key: value` lines (`title`, `tags`, anything else becomes filterable
  metadata). It is not a full YAML parser. JSON notes use `id`, `title`, `body`, `tags`, `metadata`.
- **Filters:** repeated `--tag` requires all tags; `--where key=value` is a case-insensitive exact match.
- **Excerpt:** the sentence of the best-matching chunk closest to the query.

## Measured results

`python evaluate.py` writes [results/retrieval.json](results/retrieval.json), including every
per-query rank. Corpus: 39 short authored documents (40 chunks). Two query sets, one gold document each:

- `data/queries.json`: the 12 queries from the first version, which reuse note vocabulary.
- `data/paraphrase_queries.json`: 30 reworded queries. On average only 6% of their content
  words appear in the target note (40% for the original set); 21 of the 30 share none.

| Method | Original 12: R@1 / MRR | Paraphrase 30: R@1 | R@3 | R@5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keyword coverage | 0.833 / 0.917 | 0.167 | 0.233 | 0.267 | 0.208 |
| BM25 | 0.917 / 0.958 | 0.200 | 0.267 | 0.267 | 0.231 |
| Hashed vectors (not semantic) | 0.917 / 0.958 | 0.233 | 0.267 | 0.333 | 0.299 |
| **MiniLM semantic** | 1.000 / 1.000 | **0.867** | **1.000** | **1.000** | **0.928** |

No parameters were tuned on these queries. Median search time was 81 ms for semantic search and
4-6 ms for the lexical methods (one torch thread, busy laptop). Re-syncing the 27-file folder
with no changes took 57 ms and embedded nothing.

**Where the learned model fails** (4 of 30 paraphrases not ranked first): "indoor greenery has
outgrown its container" ranks composting above repotting; "sensitive credentials showing up in
our server printouts" ranks the password-manager note above the logging note. BM25 does better
than MiniLM on both of those. "learning from an outage without pointing fingers" puts the
incident-review note third.

**Read these numbers with care.** Documents and queries were written by the same AI-assisted
process, the paraphrases were written specifically to avoid shared words (which favours the
learned model over keyword search by construction), and 39 documents is tiny. This shows the
mechanism works; it does not estimate quality on your notes.

## Tests

```bash
python -m pytest -q
```

CI installs `requirements-ci.txt` (no torch) and uses a fake concept encoder; the real-model
test runs only when `NOTES_EMBED_MODEL` points at a local model directory.

## Trade-offs and limitations

- Search is an exact scan that reloads vectors from SQLite on every query: simple and correct for
  thousands of chunks, not for millions (use an ANN index there).
- MiniLM is English-centric and truncates long inputs; chunks are capped at 120 words.
- Scores are similarities, not probabilities. Every query returns its nearest documents even when
  nothing is relevant; `min_score` exists in the API but no calibrated threshold is claimed.
- No OCR for scanned PDFs, no hybrid ranking, no access control or encryption. The index file
  holds note text in plain form, so protect it like the notes themselves.
- Single user. SQLite serialises writers; concurrent indexing is not designed for.

## Files

`importer.py` (parsing and chunking), `store.py` (index and search), `embedder.py` (MiniLM),
`search.py` (CLI), `app.py` (UI), `evaluate.py`. `notes.py` is the original dependency-free CLI
(`python notes.py eval`), which still works and supplies the hashed baseline.
