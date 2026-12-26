import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from notes import (DATA, SAMPLE, HashVectors, LocalVectors, Note, SearchIndex,
                   append_note, cosine, evaluate, load_notes, words)


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notes = load_notes(SAMPLE)
        cls.index = SearchIndex(cls.notes)
        cls.cases = json.loads((DATA / "queries.json").read_text(encoding="utf-8"))

    def test_sample_is_authored_complete_fixture(self):
        self.assertEqual(len(self.notes), 12)
        self.assertEqual(len(self.cases), 12)
        self.assertEqual({c["gold"] for c in self.cases}, {n.id for n in self.notes})

    def test_unicode_tokenizer(self):
        self.assertEqual(words("Café / CACHE!"), ["café", "cache"])

    def test_deterministic_normalized_vector(self):
        encoder = HashVectors()
        a, b, empty = encoder.encode(["retrying jobs", "retrying jobs", "the"])
        self.assertEqual(a, b)
        self.assertAlmostEqual(cosine(a, a), 1)
        self.assertEqual(len(a), 2048)
        self.assertFalse(any(empty))
        with self.assertRaises(ValueError):
            cosine([1], [1, 2])

    def test_vector_top_result_and_scores(self):
        hits = self.index.search("Prevent charging someone twice after a repeated submission", k=3)
        self.assertEqual(hits[0].note.id, "N03")
        self.assertEqual(len(hits), 3)
        self.assertEqual([h.score for h in hits], sorted((h.score for h in hits), reverse=True))
        self.assertTrue(all(0 < h.score <= 1.0000001 for h in hits))

    def test_tag_filter_is_case_insensitive_and_applied_before_limit(self):
        hits = self.index.search("retrieval evaluation", k=2, tag="AI")
        self.assertEqual(len(hits), 2)
        self.assertTrue(all("ai" in h.note.tags for h in hits))
        self.assertEqual(self.index.search("retry", tag="unknown-tag"), [])

    def test_keyword_mode_does_not_call_embedding_model(self):
        encoder = Mock()
        index = SearchIndex(self.notes, encoder)
        self.assertEqual(index.search("idempotency key", k=1, mode="keyword")[0].note.id, "N03")
        encoder.encode.assert_not_called()

    def test_ties_break_by_note_id(self):
        index = SearchIndex([Note("B", "same", [], "same"), Note("A", "same", [], "same")])
        for mode in ("keyword", "vector"):
            self.assertEqual([h.note.id for h in index.search("same", mode=mode)], ["A", "B"])

    def test_empty_query_empty_corpus_and_invalid_k(self):
        self.assertEqual(self.index.search("the?"), [])
        self.assertEqual(SearchIndex([]).search("retry"), [])
        self.assertEqual(self.index.search("unmatchedzz", mode="keyword"), [])
        with self.assertRaises(ValueError):
            self.index.search("retry", k=0)

    def test_add_round_trip_and_duplicate_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=DATA.parent / "tests") as directory:
            path = Path(directory) / "my_notes.json"
            n1 = Note("X1", "Learning", ["study"], "Test your failure path.")
            n2 = Note("X2", "Café", [], "Unicode round trip.")
            append_note(path, n1)
            append_note(path, n2)
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                append_note(path, n1)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(load_notes(path), [n1, n2])
            self.assertEqual(SearchIndex(load_notes(path)).search("Café", k=1)[0].note.id, "X2")

    def test_sample_cannot_be_mutated_by_add(self):
        before = SAMPLE.read_bytes()
        with self.assertRaises(ValueError):
            append_note(SAMPLE, Note("X", "Title", [], "Body"))
        self.assertEqual(SAMPLE.read_bytes(), before)

    @patch("notes.build_opener")
    def test_optional_embedding_http_contract_using_fixture(self, build):
        build.return_value.open.return_value = io.BytesIO(b'{"embeddings":[[3,4],[1,0]]}')
        vectors = LocalVectors("example-model").encode(["first", "second"])
        request = build.return_value.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/embed")
        self.assertEqual(json.loads(request.data), {"model": "example-model", "input": ["first", "second"]})
        self.assertAlmostEqual(vectors[0][0], 0.6)
        self.assertAlmostEqual(cosine(vectors[0], vectors[0]), 1)

    def test_evaluation_bounds(self):
        metrics = evaluate(self.index, self.cases)
        self.assertEqual(set(metrics), {"keyword", "vector"})
        for result in metrics.values():
            self.assertTrue(all(0 <= score <= 1 for score in result.values()))
            self.assertLessEqual(result["hit@1"], result["hit@3"])

    def test_cli_smoke(self):
        output = subprocess.run([sys.executable, "-B", str(DATA.parent / "notes.py"), "search",
                                 "idempotency key", "--tag", "backend", "--top-k", "1",
                                 "--mode", "keyword"], check=True, capture_output=True, text=True).stdout
        self.assertIn("N03", output)
        self.assertNotIn("N01", output)


if __name__ == "__main__":
    unittest.main()
