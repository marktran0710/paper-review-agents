from __future__ import annotations

from paper_review_agents.agents import (
    PaperQAAgent,
    ReviewerAgent,
    VerificationAgent,
    assemble_final_review,
)
from paper_review_agents.models import FinalReview
from paper_review_agents.openreviewer import OpenReviewerReviewerAgent


class ReviewPipeline:
    def __init__(
        self,
        paperqa_agent: PaperQAAgent | None = None,
        reviewer_agent: ReviewerAgent | None = None,
        verification_agent: VerificationAgent | None = None,
    ) -> None:
        self.paperqa_agent = paperqa_agent or PaperQAAgent()
        self.reviewer_agent = reviewer_agent or ReviewerAgent()
        self.verification_agent = verification_agent or VerificationAgent()

    def run(self, path: str) -> FinalReview:
        paper, lexical_index = self.paperqa_agent.run(path)
        draft = self.reviewer_agent.run(paper, lexical_index)
        verification = self.verification_agent.run(draft, lexical_index)
        return assemble_final_review(draft, verification)


def run_review(
    path: str,
    reviewer: str = "heuristic",
    openreviewer_endpoint: str | None = None,
    openreviewer_model: str = "maxidl/Llama-OpenReviewer-8B",
) -> FinalReview:
    reviewer_agent = None
    if reviewer == "openreviewer":
        reviewer_agent = OpenReviewerReviewerAgent(
            endpoint=openreviewer_endpoint,
            model=openreviewer_model,
        )
    elif reviewer != "heuristic":
        raise ValueError("reviewer must be 'heuristic' or 'openreviewer'")
    return ReviewPipeline(reviewer_agent=reviewer_agent).run(path)
