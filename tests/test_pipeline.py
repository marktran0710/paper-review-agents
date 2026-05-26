import unittest
from pathlib import Path

from paper_review_agents.formatting import format_review
from paper_review_agents.pipeline import run_review


class PipelineTest(unittest.TestCase):
    def test_pipeline_produces_review_for_sample(self) -> None:
        sample = Path("examples/sample_paper.txt")
        review = run_review(str(sample))

        self.assertIn(
            review.decision,
            {"Reject", "Weak Reject", "Borderline", "Weak Accept", "Accept"},
        )
        self.assertTrue(review.strengths)
        self.assertTrue(review.weaknesses)
        self.assertTrue(review.dream_assessment)
        self.assertTrue(review.evidence_trace)

    def test_markdown_format_contains_decision(self) -> None:
        sample = Path("examples/sample_paper.txt")
        review = run_review(str(sample))
        rendered = format_review(review, "markdown")

        self.assertIn("# Review Decision", rendered)
        self.assertIn(f"Decision: {review.decision}", rendered)
        self.assertIn("## DREAM Assessment", rendered)


if __name__ == "__main__":
    unittest.main()
