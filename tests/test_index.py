import unittest

from paper_review_agents.index import build_index
from paper_review_agents.models import Chunk


class IndexTest(unittest.TestCase):
    def test_search_returns_most_relevant_chunk_first(self) -> None:
        chunks = [
            Chunk("c1", "neural retrieval evaluation benchmark", 1, 1, 4),
            Chunk("c2", "banana orange fruit salad", 1, 1, 4),
        ]
        index = build_index(chunks)

        results = index.search("retrieval benchmark", top_k=2)

        self.assertEqual(results[0].chunk.id, "c1")
        self.assertGreater(results[0].score, 0)

    def test_empty_query_returns_no_results(self) -> None:
        index = build_index([Chunk("c1", "some text", 1, 1, 2)])

        self.assertEqual(index.search(""), [])


if __name__ == "__main__":
    unittest.main()
