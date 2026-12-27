"""Runs only when NOTES_EMBED_MODEL points at a local model directory (skipped in CI)."""
import os
from pathlib import Path
import unittest

READY = Path(os.getenv("NOTES_EMBED_MODEL", "")).joinpath("config.json").is_file()


@unittest.skipUnless(READY, "local MiniLM directory not configured")
class RealModelTests(unittest.TestCase):
    def test_differently_worded_queries_find_the_right_note(self):
        from embedder import MiniLMVectors
        from evaluate import build_index

        index = build_index(":memory:", MiniLMVectors())
        self.addCleanup(index.close)
        for query, gold in [("water keeps trickling from the spout when it is closed", "leaky-tap"),
                            ("customer got billed double because they clicked submit again", "N03")]:
            with self.subTest(query):
                self.assertIn(gold, [r.doc_id for r in index.search(query, k=3)])
                self.assertNotIn(gold, [r.doc_id for r in index.search(query, k=1, mode="keyword")])


if __name__ == "__main__":
    unittest.main()
