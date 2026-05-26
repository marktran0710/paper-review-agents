from __future__ import annotations

import json

from paper_review_agents.models import FinalReview
from paper_review_agents.prompts import FINAL_OUTPUT_TEMPLATE


def format_review(review: FinalReview, output_format: str = "markdown") -> str:
    if output_format == "json":
        return json.dumps(review.to_dict(), indent=2)
    if output_format != "markdown":
        raise ValueError("output_format must be 'markdown' or 'json'")

    return FINAL_OUTPUT_TEMPLATE.format(
        decision=review.decision,
        confidence=review.confidence,
        summary=review.summary,
        strengths=_bullets(review.strengths),
        weaknesses=_bullets(review.weaknesses),
        questions=_bullets(review.questions),
        dream_assessment=_dream_assessment(review),
        rationale=review.rationale,
        evidence_trace=_evidence_trace(review),
    ).strip()


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _evidence_trace(review: FinalReview) -> str:
    lines: list[str] = []
    for claim in review.evidence_trace:
        status = "supported" if claim.supported else "unsupported"
        evidence = ", ".join(claim.evidence_chunk_ids) or "none"
        lines.append(f"- {status}: {claim.claim} Evidence: {evidence}. {claim.note}")
    return "\n".join(lines)


def _dream_assessment(review: FinalReview) -> str:
    lines: list[str] = []
    for dimension in review.dream_assessment:
        evidence = ", ".join(dimension.evidence_chunk_ids) or "none"
        lines.append(f"- {dimension.name}: {dimension.score:.2f} Evidence: {evidence}.")
        for finding in dimension.findings:
            lines.append(f"  - {finding}")
    return "\n".join(lines) if lines else "- No DREAM assessment was generated."
