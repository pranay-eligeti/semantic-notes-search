"""Index behaviour with a clearly fake concept encoder (no model needed)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from notes import words
from search import main, parse_where
from store import NoteIndex


class FakeEncoder:
    """Test fixture: maps a few synonyms onto shared dimensions. Not a model."""
    concepts = [{"faucet", "tap", "drip", "dripping"}, {"bike", "bicycle", "chain"}, {"bread", "dough"}]

    def __init__(self, name="fake-v1"):
        self.name = name
        self.encoded: list[str] = []

    def encode(self, texts):
        self.encoded += texts
        return [[float(len(c & set(words(t)))) for c in self.concepts] + [0.1] for t in texts]


class StoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name) / "notes"
        self.db = Path(temp.name) / "index.db"
        self.dir.mkdir()
        self.note("plumbing", "[repair]", "home", "Replace the washer in the tap. It stops the drip.")
        self.note("cycling", "[repair, sport]", "hobby", "Lubricate the bicycle chain after rain.")
        self.note("baking", "[cooking]", "home", "Let the dough rise. Bake the bread until brown.")

    def note(self, name, tags, area, body):
        (self.dir / f"{name}.md").write_text(f"---\ntags: {tags}\narea: {area}\n---\n{body}\n", encoding="utf-8")

    def open(self, encoder=None):
        index = NoteIndex(self.db, encoder or FakeEncoder())
        self.addCleanup(index.close)
        return index

    def test_persists_and_only_reembeds_changes(self):
        first = self.open()
        self.assertEqual(sorted(first.sync(self.dir).added), ["baking", "cycling", "plumbing"])
        first.close()
        encoder = FakeEncoder()
        index = self.open(encoder)
        report = index.sync(self.dir)
        self.assertEqual((report.unchanged, report.added, encoder.encoded), (3, [], []))
        self.note("baking", "[cooking]", "home", "Knead the dough twice.")
        (self.dir / "cycling.md").unlink()
        self.note("new", "[]", "home", "Fresh note.")
        report = index.sync(self.dir)
        self.assertEqual((report.added, report.updated, report.removed, report.unchanged),
                         (["new"], ["baking"], ["cycling"], 1))
        self.assertEqual(len(encoder.encoded), 2)
        self.assertEqual(index.stats()["documents"], 3)

    def test_broken_file_keeps_last_good_copy_and_other_sources_survive(self):
        index = self.open()
        index.sync(self.dir)
        (self.dir / "baking.md").write_bytes(b"\xff\xfe\xfa")
        report = index.sync(self.dir)
        self.assertIn("baking.md", report.errors)
        self.assertEqual(report.removed, [])
        other = self.dir.parent / "other.txt"
        other.write_text("Second source.", encoding="utf-8")
        self.assertEqual(index.sync(other).removed, [])
        self.assertEqual(index.stats()["documents"], 4)

    def test_embedding_failure_rolls_back_the_whole_sync(self):
        index = self.open()
        with patch.object(index.encoder, "encode", side_effect=[[[1, 0, 0, 0]], RuntimeError("boom")]):
            with self.assertRaises(RuntimeError):
                index.sync(self.dir)
        self.assertEqual(index.stats()["documents"], 0)

    def test_changing_encoder_reembeds_stored_chunks(self):
        first = self.open()
        first.sync(self.dir)
        first.close()
        encoder = FakeEncoder("fake-v2")
        index = self.open(encoder)
        self.assertEqual(index.reembedded, 3)
        self.assertEqual(len(encoder.encoded), 3)
        self.assertEqual(index.stats()["encoder"], "fake-v2")

    def test_meaning_search_filters_and_excerpt(self):
        index = self.open()
        index.sync(self.dir)
        top = index.search("leaking faucet", k=1)[0]
        self.assertEqual(top.doc_id, "plumbing")
        self.assertIn("washer in the tap", top.excerpt)
        self.assertEqual(index.search("leaking faucet", mode="keyword"), [])
        self.assertEqual(index.search("bicycle chain", mode="bm25")[0].doc_id, "cycling")
        self.assertEqual([r.doc_id for r in index.search("faucet", tags=["REPAIR", "sport"])], ["cycling"])
        self.assertEqual([r.doc_id for r in index.search("faucet", where={"Area": "Hobby"})], ["cycling"])
        self.assertEqual(index.search("faucet", tags=["absent"]), [])
        self.assertEqual([r.doc_id for r in index.search("faucet", min_score=0.5)], ["plumbing"])

    def test_invalid_arguments_and_bad_database(self):
        index = self.open()
        self.assertEqual(index.search("anything"), [])
        self.assertEqual(index.search("  "), [])
        for bad in ({"k": 0}, {"mode": "fuzzy"}):
            with self.assertRaises(ValueError):
                index.search("x", **bad)
        with self.assertRaises(ValueError):
            parse_where(["area"])
        junk = self.dir.parent / "junk.db"
        junk.write_bytes(b"this is not sqlite" * 20)
        with self.assertRaises(ValueError):
            NoteIndex(junk, FakeEncoder())

    def test_cli_index_and_query_with_hash_backend(self):
        common = ["--db", str(self.db), "--backend", "hash"]
        with patch("sys.stdout.write") as out, patch("sys.stderr.write"):
            self.assertEqual(main([*common, "index", str(self.dir)]), 0)
            self.assertEqual(main([*common, "query", "bicycle chain", "--json"]), 0)
            self.assertEqual(main([*common, "query", "x", "--where", "bad"]), 1)
            self.assertEqual(main([*common, "index", str(self.dir / "missing")]), 1)
        printed = "".join(c.args[0] for c in out.call_args_list)
        self.assertIn('"doc_id": "cycling"', printed)


class SampleDataTests(unittest.TestCase):
    def test_labelled_queries_point_at_existing_documents(self):
        root = Path(__file__).resolve().parents[1] / "data"
        ids = {n["id"] for n in json.loads((root / "notes.json").read_text(encoding="utf-8"))}
        ids |= {p.stem for p in (root / "corpus").glob("*.md")}
        cases = json.loads((root / "paraphrase_queries.json").read_text(encoding="utf-8"))
        self.assertEqual((len(ids), len(cases)), (39, 30))
        self.assertTrue({c["gold"] for c in cases} <= ids)


if __name__ == "__main__":
    unittest.main()
