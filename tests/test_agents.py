import unittest

from paper_review_agents.agents import (
    PaperQAAgent,
    ReviewerAgent,
    VerificationAgent,
    assemble_final_review,
)


class AgentsTest(unittest.TestCase):
    def test_agents_generate_verified_review(self) -> None:
        paper, index = PaperQAAgent().run("examples/sample_paper.txt")
        draft = ReviewerAgent().run(paper, index)
        report = VerificationAgent().run(draft, index)
        final = assemble_final_review(draft, report)

        self.assertTrue(draft.summary)
        self.assertTrue(draft.support_claims)
        self.assertEqual(len(draft.dream_assessment), 10)
        dimension_names = {dimension.name for dimension in draft.dream_assessment}
        self.assertIn("Writing Quality", dimension_names)
        self.assertIn("Key-Information Coverage", dimension_names)
        self.assertIn("Reasoning Quality", dimension_names)
        self.assertIn("Factuality", dimension_names)
        self.assertIn("Citation Integrity", dimension_names)
        self.assertIn("Domain Authoritativeness", dimension_names)
        self.assertIn("Domain-Retrieved Evidence", dimension_names)
        self.assertIn("RMC Multi-Agent Coverage", dimension_names)
        self.assertIn("Reflective Memory Readiness", dimension_names)
        self.assertIn("Standardized Decision Readiness", dimension_names)
        self.assertEqual(final.decision, report.adjusted_decision)
        self.assertEqual(final.evidence_trace, report.verified_claims)
        self.assertEqual(final.dream_assessment, draft.dream_assessment)

    def test_verifier_downgrades_when_claims_are_unsupported(self) -> None:
        paper, index = PaperQAAgent().run("examples/sample_paper.txt")
        draft = ReviewerAgent().run(paper, index)
        draft.preliminary_decision = "Accept"
        draft.support_claims = [
            "zyxqv orbital-nectar theorem",
            "plomvax clinical moonshot registry",
        ]

        report = VerificationAgent().run(draft, index)

        self.assertEqual(report.adjusted_decision, "Weak Accept")
        self.assertTrue(any(not claim.supported for claim in report.verified_claims))


if __name__ == "__main__":
    unittest.main()
