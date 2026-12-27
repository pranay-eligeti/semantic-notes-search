# 30-second demo

Index once beforehand (loading the model takes a while the first time):

```bash
python search.py index data/notes.json data/corpus
```

1. Meaning, not words:
   `python search.py query "water keeps trickling from the spout when it is closed"`
   The dripping-faucet note ranks first although the query never says "tap" or "faucet".
2. Same query with keywords:
   `python search.py query "water keeps trickling from the spout when it is closed" --mode bm25`
   A tomato-watering note wins because it shares the word "water".
3. Filters: `python search.py query "customer got billed double because they clicked submit again" --tag backend`
4. Incremental index: run `python search.py index data/corpus` again and point at `added 0, updated 0 ... unchanged 27`.
5. Numbers: open `results/retrieval.json` (paraphrase Recall@1 0.87 vs BM25 0.20 on a small authored set).
