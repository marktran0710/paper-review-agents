import tempfile
import unittest
from pathlib import Path

from paper_review_agents.document import DocumentReadError, read_document


class DocumentTest(unittest.TestCase):
    def test_reads_markdown_title_from_first_heading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.md"
            path.write_text("# Test Paper\n\nAbstract text.", encoding="utf-8")

            document = read_document(path)

        self.assertEqual(document.title, "Test Paper")
        self.assertEqual(len(document.pages), 1)
        self.assertIn("Abstract text.", document.text)

    def test_raises_for_missing_file(self) -> None:
        with self.assertRaises(DocumentReadError):
            read_document("missing-paper.txt")

    def test_raises_for_unsupported_extension(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.docx"
            path.write_text("content", encoding="utf-8")

            with self.assertRaises(DocumentReadError):
                read_document(path)


if __name__ == "__main__":
    unittest.main()
