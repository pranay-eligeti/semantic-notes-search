import json
from pathlib import Path
import tempfile
import unittest

from importer import chunk_text, discover, load_file, parse_frontmatter, split_tags
from tests.make_pdf import write_pdf


class ImporterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def write(self, name: str, content: str) -> Path:
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def test_markdown_frontmatter_becomes_title_tags_metadata(self):
        path = self.write("a.md", "---\ntitle: My Note\ntags: [One, 'two', One]\nArea: work\n---\n\nBody text.\n")
        document = load_file(path, "sub/a.md")[0]
        self.assertEqual((document.doc_id, document.title, document.tags), ("sub/a", "My Note", ["One", "two"]))
        self.assertEqual(document.metadata, {"area": "work", "type": "md"})
        self.assertEqual(document.sections, [(None, "Body text.")])

    def test_heading_or_filename_is_the_fallback_title(self):
        self.assertEqual(load_file(self.write("h.md", "# Heading\nText."))[0].title, "Heading")
        self.assertEqual(load_file(self.write("plain.txt", "Text."))[0].title, "plain")

    def test_json_notes_and_pdf_pages(self):
        rows = [{"id": "J1", "title": "T", "tags": "a, b", "body": "B", "metadata": {"Year": 2026}}]
        document = load_file(self.write("n.json", json.dumps(rows)))[0]
        self.assertEqual((document.doc_id, document.tags, document.metadata["year"]), ("J1", ["a", "b"], "2026"))
        write_pdf(self.dir / "m.pdf", ["Page one.", "", "Page three."])
        pdf = load_file(self.dir / "m.pdf")[0]
        self.assertEqual([page for page, _ in pdf.sections], [1, 3])

    def test_invalid_inputs_raise_readable_errors(self):
        cases = {"e.md": "---\ntitle: x\n---\n", "o.json": "{}", "x.json": "[{\"id\": \"1\"}]",
                 "s.json": "[", "d.json": "[" * 100_000, "f.md": "---\nnocolon\n---\nbody", "p.pdf": "not a pdf", "i.csv": "a,b"}
        for name, content in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                load_file(self.write(name, content))
        (self.dir / "bin.txt").write_bytes(b"\xff\xfe\xfa")
        with self.assertRaises(ValueError):
            load_file(self.dir / "bin.txt")
        with self.assertRaises(ValueError):
            split_tags(3)

    def test_discover_skips_hidden_and_unsupported(self):
        self.write("b.md", "x")
        self.write("sub/a.txt", "x")
        self.write(".hidden/c.md", "x")
        self.write("d.png", "x")
        self.assertEqual([name for _, name in discover(self.dir)], ["b.md", "sub/a.txt"])
        with self.assertRaises(ValueError):
            discover(self.dir / "nope")

    def test_chunking_limits_and_overlap(self):
        text = " ".join(f"Sentence number {i} has five words." for i in range(20))
        chunks = chunk_text(text, max_words=20, overlap=7)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c.split()) <= 20 for c in chunks))
        self.assertIn(chunks[0].split(". ")[-1].rstrip("."), chunks[1])
        self.assertEqual(chunk_text("short"), ["short"])
        self.assertEqual(parse_frontmatter("no block")[0], {})


if __name__ == "__main__":
    unittest.main()
