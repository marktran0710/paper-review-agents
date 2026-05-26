import os
import unittest

from paper_review_agents.openreviewer import OpenAICompatibleOpenReviewerClient


class OpenReviewerIntegrationTest(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("OPENREVIEWER_ENDPOINT"),
        "set OPENREVIEWER_ENDPOINT to test a served OpenReviewer model",
    )
    def test_served_openreviewer_model_returns_review_markdown(self) -> None:
        client = OpenAICompatibleOpenReviewerClient(
            endpoint=os.environ["OPENREVIEWER_ENDPOINT"],
            timeout_seconds=180,
        )

        review = client.generate_review(
            "Abstract\nThis paper proposes a small retrieval-based paper review assistant.",
            "## Summary\n## Strengths\n## Weaknesses\n## Questions\n## Rating",
        )

        self.assertIn("##", review)
        self.assertGreater(len(review), 100)


if __name__ == "__main__":
    unittest.main()
