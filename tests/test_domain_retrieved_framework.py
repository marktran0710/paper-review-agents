import unittest

from paper_review_agents.agents import ReviewerAgent
from paper_review_agents.chunking import chunk_document
from paper_review_agents.index import build_index
from paper_review_agents.models import Document, DocumentPage, PaperQAResult


class DomainRetrievedFrameworkTest(unittest.TestCase):
    def test_reviewer_includes_local_dream_paper_dimensions(self) -> None:
        text = """# Domain Evidence Review Assistant

Abstract
This paper proposes a peer review assistant for NLP and machine learning papers.

Introduction
The motivation is to improve review consistency with OpenReview-style evidence.

Method
The method uses domain retrieval from ACL and EMNLP literature, a readability
agent, a methodology agent, a contribution agent, and a final judgment agent.

Experiments
We compare against baselines on a benchmark dataset, report ablation results,
and evaluate robustness, reproducibility, and limitations.

Related Work
Prior work includes peer review generation, retrieval-augmented generation, and
automated critique systems.

Limitations
The system can fail when retrieved evidence is noisy or biased.

Reproducibility
The implementation, control prompts, and dataset configuration are documented.
"""
        paper, index = _paper_from_text(text)

        draft = ReviewerAgent().run(paper, index)
        dimensions = {dimension.name: dimension for dimension in draft.dream_assessment}

        self.assertGreaterEqual(dimensions["Domain-Retrieved Evidence"].score, 0.5)
        self.assertGreaterEqual(dimensions["RMC Multi-Agent Coverage"].score, 0.8)
        self.assertGreaterEqual(dimensions["Reflective Memory Readiness"].score, 0.5)
        self.assertGreaterEqual(dimensions["Standardized Decision Readiness"].score, 0.8)

    def test_sparse_paper_gets_domain_framework_questions(self) -> None:
        text = """# Sparse Idea

Abstract
This note proposes an idea.
"""
        paper, index = _paper_from_text(text)

        draft = ReviewerAgent().run(paper, index)

        self.assertTrue(
            any("external domain literature" in question for question in draft.questions)
        )
        self.assertTrue(
            any("reflective-memory cues" in question for question in draft.questions)
        )

    def test_pdf_style_citations_count_toward_citation_integrity(self) -> None:
        text = """# Cited Paper

Abstract
This paper studies review generation.

Introduction
Prior research includes Johnson et al. , 2018 and Dycke et al., 2023.

Method
The method evaluates a benchmark dataset.

Experiments
The results compare against baselines.

References
Johnson et al. 2018. Peer review.
Dycke et al. 2023. NLPeer.
"""
        paper, index = _paper_from_text(text)

        draft = ReviewerAgent().run(paper, index)
        dimensions = {dimension.name: dimension for dimension in draft.dream_assessment}

        self.assertGreater(dimensions["Citation Integrity"].score, 0)


def _paper_from_text(text: str) -> tuple[PaperQAResult, object]:
    document = Document(
        path="memory://paper.txt",
        title="Domain Evidence Review Assistant",
        pages=[DocumentPage(number=1, text=text)],
    )
    chunks = chunk_document(document, max_tokens=120, overlap=20)
    index = build_index(chunks)
    paper = PaperQAResult(document=document, chunks=chunks, index=index.snapshot)
    return paper, index


if __name__ == "__main__":
    unittest.main()
