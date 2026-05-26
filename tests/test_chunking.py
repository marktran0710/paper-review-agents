import unittest

from paper_review_agents.chunking import chunk_document, tokenize
from paper_review_agents.models import Document, DocumentPage


class ChunkingTest(unittest.TestCase):
    def test_tokenize_normalizes_words_and_numbers(self) -> None:
        self.assertEqual(
            tokenize("Method-1 improves OOD_results."),
            ["method-1", "improves", "ood_results"],
        )

    def test_chunk_document_preserves_page_ids(self) -> None:
        document = Document(
            path="paper.txt",
            title="Paper",
            pages=[
                DocumentPage(number=1, text="Abstract\n\n" + "alpha " * 12),
                DocumentPage(number=2, text="Method\n\n" + "beta " * 12),
            ],
        )

        chunks = chunk_document(document, max_tokens=10, overlap=2)

        self.assertTrue(chunks)
        self.assertEqual(chunks[0].id, "p001-c001")
        self.assertTrue(any(chunk.id.startswith("p002-") for chunk in chunks))
        self.assertTrue(all(chunk.token_count <= 10 for chunk in chunks))

    def test_chunk_document_validates_window_settings(self) -> None:
        document = Document(path="x", title="x", pages=[DocumentPage(1, "text")])

        with self.assertRaises(ValueError):
            chunk_document(document, max_tokens=0)
        with self.assertRaises(ValueError):
            chunk_document(document, max_tokens=10, overlap=10)


if __name__ == "__main__":
    unittest.main()
