from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class DocumentPage:
    number: int
    text: str


@dataclass(frozen=True)
class Document:
    path: str
    title: str
    pages: list[DocumentPage]

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    page_start: int
    page_end: int
    token_count: int


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


@dataclass
class PaperIndex:
    chunks: list[Chunk]
    vocabulary_size: int


@dataclass
class PaperQAResult:
    document: Document
    chunks: list[Chunk]
    index: PaperIndex


@dataclass
class DreamDimension:
    name: str
    score: float
    findings: list[str]
    evidence_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class ReviewDraft:
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    questions: list[str]
    preliminary_decision: str
    confidence: float
    support_claims: list[str] = field(default_factory=list)
    dream_assessment: list[DreamDimension] = field(default_factory=list)


@dataclass
class VerifiedClaim:
    claim: str
    supported: bool
    evidence_chunk_ids: list[str]
    note: str


@dataclass
class VerificationReport:
    verified_claims: list[VerifiedClaim]
    adjusted_decision: str
    confidence: float
    rationale: str


@dataclass
class FinalReview:
    decision: str
    confidence: float
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    questions: list[str]
    dream_assessment: list[DreamDimension]
    evidence_trace: list[VerifiedClaim]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
