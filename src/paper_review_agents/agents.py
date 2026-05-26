from __future__ import annotations

import re

from paper_review_agents.chunking import chunk_document
from paper_review_agents.document import read_document
from paper_review_agents.index import LexicalIndex, build_index
from paper_review_agents.models import (
    DreamDimension,
    FinalReview,
    PaperQAResult,
    ReviewDraft,
    VerifiedClaim,
    VerificationReport,
)


SECTION_KEYWORDS = {
    "abstract": ["abstract"],
    "introduction": ["introduction", "motivation"],
    "method": ["method", "methodology", "approach", "model", "algorithm"],
    "experiments": ["experiment", "evaluation", "results", "benchmark"],
    "related_work": ["related work", "prior work", "background"],
    "limitations": ["limitation", "limitations", "threat", "failure", "future work"],
    "reproducibility": ["dataset", "code", "hyperparameter", "implementation"],
}

DECISIONS = ["Reject", "Weak Reject", "Borderline", "Weak Accept", "Accept"]


class PaperQAAgent:
    def run(self, path: str) -> tuple[PaperQAResult, LexicalIndex]:
        document = read_document(path)
        chunks = chunk_document(document)
        lexical_index = build_index(chunks)
        return PaperQAResult(document=document, chunks=chunks, index=lexical_index.snapshot), lexical_index


class ReviewerAgent:
    def run(self, paper: PaperQAResult, lexical_index: LexicalIndex) -> ReviewDraft:
        text = paper.document.text
        section_hits = _section_hits(text)
        dream_assessment = _dream_assessment(section_hits, text, lexical_index)
        strengths = _strengths(section_hits, lexical_index, dream_assessment)
        weaknesses = _weaknesses(section_hits, text, dream_assessment)
        questions = _questions(section_hits, dream_assessment)
        structural_score = _score(section_hits, len(paper.chunks), weaknesses)
        dream_score = _average_score(dream_assessment)
        score = round((structural_score * 0.65) + (dream_score * 0.35), 3)
        preliminary_decision = _decision_from_score(score)
        confidence = min(0.9, max(0.35, 0.45 + abs(score - 0.5)))
        summary = _summary(paper.document.title, section_hits, score, dream_score)
        support_claims = _support_claims(strengths, weaknesses, dream_assessment)

        return ReviewDraft(
            summary=summary,
            strengths=strengths,
            weaknesses=weaknesses,
            questions=questions,
            preliminary_decision=preliminary_decision,
            confidence=round(confidence, 2),
            support_claims=support_claims,
            dream_assessment=dream_assessment,
        )


class VerificationAgent:
    def run(self, draft: ReviewDraft, lexical_index: LexicalIndex) -> VerificationReport:
        verified_claims: list[VerifiedClaim] = []
        unsupported = 0

        for claim in draft.support_claims:
            evidence = lexical_index.search(claim, top_k=3)
            supported = bool(evidence) and evidence[0].score >= 0.08
            if not supported:
                unsupported += 1
            verified_claims.append(
                VerifiedClaim(
                    claim=claim,
                    supported=supported,
                    evidence_chunk_ids=[result.chunk.id for result in evidence],
                    note=_verification_note(supported, evidence),
                )
            )

        adjusted_decision = draft.preliminary_decision
        if unsupported >= 2:
            adjusted_decision = _downgrade(draft.preliminary_decision)

        confidence = max(0.25, draft.confidence - (unsupported * 0.08))
        rationale = _verification_rationale(unsupported, draft.preliminary_decision, adjusted_decision)
        return VerificationReport(
            verified_claims=verified_claims,
            adjusted_decision=adjusted_decision,
            confidence=round(confidence, 2),
            rationale=rationale,
        )


def assemble_final_review(draft: ReviewDraft, report: VerificationReport) -> FinalReview:
    return FinalReview(
        decision=report.adjusted_decision,
        confidence=report.confidence,
        summary=draft.summary,
        strengths=draft.strengths,
        weaknesses=draft.weaknesses,
        questions=draft.questions,
        dream_assessment=draft.dream_assessment,
        evidence_trace=report.verified_claims,
        rationale=report.rationale,
    )


def _section_hits(text: str) -> dict[str, int]:
    lowered = text.lower()
    hits: dict[str, int] = {}
    for section, keywords in SECTION_KEYWORDS.items():
        hits[section] = sum(len(re.findall(rf"\b{re.escape(keyword)}\b", lowered)) for keyword in keywords)
    return hits


def _dream_assessment(
    section_hits: dict[str, int], text: str, lexical_index: LexicalIndex
) -> list[DreamDimension]:
    lowered = text.lower()
    return [
        _writing_quality_dimension(section_hits, text, lexical_index),
        _key_information_coverage_dimension(section_hits, lowered, lexical_index),
        _reasoning_quality_dimension(section_hits, lexical_index),
        _factuality_dimension(section_hits, lexical_index),
        _citation_integrity_dimension(lowered, lexical_index),
        _domain_authoritativeness_dimension(lowered, lexical_index),
        _domain_retrieved_evidence_dimension(section_hits, lowered, lexical_index),
        _rmc_multi_agent_dimension(section_hits, lowered, lexical_index),
        _reflective_memory_readiness_dimension(section_hits, lowered, lexical_index),
        _standardized_decision_readiness_dimension(section_hits, lowered, lexical_index),
    ]


def _writing_quality_dimension(
    section_hits: dict[str, int], text: str, lexical_index: LexicalIndex
) -> DreamDimension:
    expected = ["abstract", "introduction", "method", "experiments"]
    present = [section for section in expected if section_hits[section] > 0]
    paragraph_count = len([p for p in re.split(r"\n\s*\n", text) if p.strip()])
    organization = len(present) / len(expected)
    fluency = 1.0 if paragraph_count >= 4 else max(0.25, paragraph_count / 4)
    score = (organization + fluency) / 2
    evidence = _evidence_ids(lexical_index, "abstract introduction method experiments")
    findings = [
        "Writing Quality follows DREAM's static presentation metric: ideas/content, organization, and sentence-level fluency."
    ]
    missing = [section for section in expected if section_hits[section] == 0]
    if missing:
        findings.append(f"Organization is weakened by missing sections: {', '.join(missing)}.")
    else:
        findings.append("The paper exposes a clear academic structure for review.")
    return DreamDimension("Writing Quality", round(score, 2), findings, evidence)


def _key_information_coverage_dimension(
    section_hits: dict[str, int], lowered_text: str, lexical_index: LexicalIndex
) -> DreamDimension:
    checklist = {
        "research problem or motivation": section_hits["abstract"] > 0 or section_hits["introduction"] > 0,
        "method or approach": section_hits["method"] > 0,
        "evaluation or result evidence": section_hits["experiments"] > 0,
        "comparison to prior work": section_hits["related_work"] > 0,
        "limitations or risks": section_hits["limitations"] > 0,
        "reproducibility details": section_hits["reproducibility"] > 0,
        "freshness or temporal scope": any(
            word in lowered_text for word in ["current", "latest", "recent", "2024", "2025", "2026"]
        ),
    }
    covered = [name for name, present in checklist.items() if present]
    missing = [name for name, present in checklist.items() if not present]
    score = len(covered) / len(checklist)
    evidence = _merged_evidence_ids(
        lexical_index,
        [
            "problem motivation contribution",
            "method approach",
            "experiment result benchmark",
            "limitations reproducibility recent",
        ],
    )
    findings = [
        "Key-Information Coverage follows DREAM's adaptive checklist idea using paper-specific essential facts."
    ]
    if missing:
        findings.append(f"Missing key information: {', '.join(missing)}.")
    else:
        findings.append("The paper covers the expected key information for a complete technical review.")
    return DreamDimension("Key-Information Coverage", round(score, 2), findings, evidence)


def _reasoning_quality_dimension(
    section_hits: dict[str, int], lexical_index: LexicalIndex
) -> DreamDimension:
    deductions = 0.0
    gaps: list[str] = []
    if section_hits["method"] == 0:
        deductions += 0.25
        gaps.append("method-to-claim reasoning is hard to inspect")
    if section_hits["experiments"] == 0:
        deductions += 0.25
        gaps.append("empirical conclusions lack visible validation")
    if section_hits["limitations"] == 0:
        deductions += 0.15
        gaps.append("counter-evidence and boundary conditions are underdeveloped")
    if section_hits["related_work"] == 0:
        deductions += 0.10
        gaps.append("comparative reasoning against prior work is thin")
    score = max(0.0, 1.0 - deductions)
    evidence = _merged_evidence_ids(
        lexical_index,
        ["method approach inference", "results conclusion evidence", "limitations counter evidence"],
    )
    findings = [
        "Reasoning Quality follows DREAM's agentic validation-plan idea: extract reasoning chains, verify evidence, and deduct for gaps."
    ]
    if gaps:
        findings.append(f"Reasoning gaps: {', '.join(gaps)}.")
    else:
        findings.append("The method, evidence, comparison, and caveats support a coherent reasoning chain.")
    return DreamDimension("Reasoning Quality", round(score, 2), findings, evidence)


def _factuality_dimension(
    section_hits: dict[str, int], lexical_index: LexicalIndex
) -> DreamDimension:
    claim_queries = {
        "problem framing": "research problem motivation contribution",
        "method description": "method approach algorithm model",
        "evaluation result": "experiment evaluation result benchmark",
        "limitations": "limitation failure threat future work",
    }
    supported = []
    partial = []
    unverifiable = []
    evidence: list[str] = []
    for label, query in claim_queries.items():
        results = lexical_index.search(query, top_k=2)
        evidence.extend(result.chunk.id for result in results)
        best = results[0].score if results else 0.0
        if best >= 0.14:
            supported.append(label)
        elif best >= 0.08:
            partial.append(label)
        else:
            unverifiable.append(label)
    denominator = len(supported) + len(partial) + len(unverifiable)
    score = (len(supported) + 0.5 * len(partial)) / denominator if denominator else 0.0
    findings = [
        "Factuality follows DREAM's support/partial/contradict/unverifiable scoring style using retrieved paper evidence."
    ]
    if unverifiable:
        findings.append(f"Unverifiable or weakly supported areas: {', '.join(unverifiable)}.")
    else:
        findings.append("Core review claims have at least partial support in the indexed paper.")
    return DreamDimension(
        "Factuality",
        round(score, 2),
        findings,
        sorted(set(evidence)),
    )


def _citation_integrity_dimension(lowered_text: str, lexical_index: LexicalIndex) -> DreamDimension:
    has_references = "references" in lowered_text or "bibliography" in lowered_text
    citation_count = len(
        re.findall(
            r"\[[0-9,\s-]+\]|\b[a-z][a-z-]+\s+et\s+al\.\s*,?\s*\d{4}\b",
            lowered_text,
        )
    )
    url_count = lowered_text.count("http://") + lowered_text.count("https://")
    attribution = min(1.0, citation_count / 6)
    faithfulness_proxy = 1.0 if has_references else 0.5 if citation_count or url_count else 0.0
    score = _harmonic_mean(attribution, faithfulness_proxy)
    evidence = _merged_evidence_ids(lexical_index, ["references citation doi arxiv github http"])
    findings = [
        "Citation Integrity approximates DREAM's claim attribution and citation faithfulness workflow."
    ]
    if score == 0:
        findings.append("No explicit citation or reference structure was detected.")
    elif has_references:
        findings.append("The paper includes citation markers or a reference section for attribution checks.")
    else:
        findings.append("Some citation markers were detected, but a clear reference section was not found.")
    return DreamDimension("Citation Integrity", round(score, 2), findings, evidence)


def _domain_authoritativeness_dimension(lowered_text: str, lexical_index: LexicalIndex) -> DreamDimension:
    high_authority = ["doi", "arxiv", "proceedings", "journal", "conference", "university"]
    moderate_authority = ["github", "huggingface", "dataset", "benchmark", "technical report"]
    low_authority = ["blog", "reddit", "twitter", "x.com", "medium.com"]
    high_hits = sum(lowered_text.count(term) for term in high_authority)
    moderate_hits = sum(lowered_text.count(term) for term in moderate_authority)
    low_hits = sum(lowered_text.count(term) for term in low_authority)
    total = high_hits + moderate_hits + low_hits
    if total == 0:
        score = 0.5 if "references" in lowered_text else 0.0
    else:
        score = ((high_hits * 1.0) + (moderate_hits * 0.6) + (low_hits * 0.2)) / total
    evidence = _merged_evidence_ids(
        lexical_index,
        ["doi arxiv journal conference github huggingface dataset references"],
    )
    findings = [
        "Domain Authoritativeness follows DREAM's source credibility scoring, adapted to citation/source signals in the paper."
    ]
    if total == 0:
        findings.append("The paper does not expose enough source-domain signals for a strong authority judgment.")
    else:
        findings.append(
            f"Detected authority signals: high={high_hits}, moderate={moderate_hits}, low={low_hits}."
        )
    return DreamDimension("Domain Authoritativeness", round(score, 2), findings, evidence)


def _domain_retrieved_evidence_dimension(
    section_hits: dict[str, int], lowered_text: str, lexical_index: LexicalIndex
) -> DreamDimension:
    domain_terms = [
        "nlp",
        "machine learning",
        "legal",
        "acl",
        "emnlp",
        "neurips",
        "science",
        "openreview",
        "benchmark",
        "dataset",
    ]
    domain_hits = sum(1 for term in domain_terms if term in lowered_text)
    coarse_query_score = _best_score(lexical_index, "title abstract keywords topic domain")
    fine_query_score = _best_score(
        lexical_index,
        "abstract method contribution limitation related work evidence",
    )
    retrieval_proxy = sum(
        [
            1.0 if domain_hits >= 2 else 0.5 if domain_hits == 1 else 0.0,
            1.0 if coarse_query_score >= 0.08 else 0.0,
            1.0 if fine_query_score >= 0.08 else 0.0,
            1.0 if section_hits["related_work"] > 0 else 0.0,
        ]
    )
    score = retrieval_proxy / 4
    evidence = _merged_evidence_ids(
        lexical_index,
        [
            "title abstract keywords topic domain",
            "related work domain evidence benchmark dataset",
            "abstract method contribution limitation",
        ],
    )
    findings = [
        "Domain-Retrieved Evidence follows the local DREAM paper's two-stage retrieval idea: coarse keyphrase matching followed by finer title/abstract alignment."
    ]
    if score < 0.5:
        findings.append("The paper exposes limited domain-retrieval signals for cross-paper grounding.")
    else:
        findings.append("The paper exposes enough topic and related-work signals for retrieval-augmented review grounding.")
    return DreamDimension("Domain-Retrieved Evidence", round(score, 2), findings, evidence)


def _rmc_multi_agent_dimension(
    section_hits: dict[str, int], lowered_text: str, lexical_index: LexicalIndex
) -> DreamDimension:
    gates = {
        "summary agent": section_hits["abstract"] > 0,
        "readability agent": bool(re.search(r"\n\s*(introduction|method|experiments|results|conclusion)", lowered_text)),
        "methodology agent": section_hits["method"] > 0 and section_hits["experiments"] > 0,
        "contribution agent": section_hits["related_work"] > 0 or "contribution" in lowered_text,
        "final judgment agent": section_hits["limitations"] > 0 or section_hits["reproducibility"] > 0,
    }
    covered = [name for name, present in gates.items() if present]
    missing = [name for name, present in gates.items() if not present]
    score = len(covered) / len(gates)
    evidence = _merged_evidence_ids(
        lexical_index,
        [
            "abstract summary",
            "readability organization structure",
            "methodology experiment soundness",
            "contribution novelty related work",
            "final judgment limitations reproducibility",
        ],
    )
    findings = [
        "RMC Multi-Agent Coverage follows the local DREAM paper's Summary, Readability, Methodology, Contribution, and Final Judgment agent split."
    ]
    if missing:
        findings.append(f"Weaker agent coverage: {', '.join(missing)}.")
    else:
        findings.append("All local DREAM multi-agent review roles have usable signals.")
    return DreamDimension("RMC Multi-Agent Coverage", round(score, 2), findings, evidence)


def _reflective_memory_readiness_dimension(
    section_hits: dict[str, int], lowered_text: str, lexical_index: LexicalIndex
) -> DreamDimension:
    memory_cues = [
        "limitation",
        "limitations",
        "ablation",
        "robustness",
        "failure",
        "bias",
        "threat",
        "reproducibility",
        "baseline",
        "control",
    ]
    cue_hits = sum(1 for cue in memory_cues if cue in lowered_text)
    score = min(1.0, cue_hits / 5)
    evidence = _merged_evidence_ids(
        lexical_index,
        ["limitations ablation robustness failure bias baseline control reproducibility"],
    )
    findings = [
        "Reflective Memory Readiness follows the local DREAM paper's idea of reusing past review errors as correction cues."
    ]
    if score < 0.5:
        findings.append("Few explicit cues were found for memory-style correction of repeated review mistakes.")
    else:
        findings.append("The paper includes limitation, robustness, baseline, or reproducibility cues useful for memory-guided review.")
    return DreamDimension("Reflective Memory Readiness", round(score, 2), findings, evidence)


def _standardized_decision_readiness_dimension(
    section_hits: dict[str, int], lowered_text: str, lexical_index: LexicalIndex
) -> DreamDimension:
    standard_fields = {
        "summary": section_hits["abstract"] > 0,
        "strengths basis": section_hits["method"] > 0 or "contribution" in lowered_text,
        "weaknesses basis": section_hits["limitations"] > 0,
        "questions basis": section_hits["reproducibility"] > 0 or section_hits["experiments"] > 0,
        "numeric rating basis": section_hits["experiments"] > 0 and section_hits["method"] > 0,
        "decision basis": section_hits["experiments"] > 0 and section_hits["limitations"] > 0,
    }
    ready = [name for name, present in standard_fields.items() if present]
    missing = [name for name, present in standard_fields.items() if not present]
    score = len(ready) / len(standard_fields)
    evidence = _merged_evidence_ids(
        lexical_index,
        ["summary strengths weaknesses questions soundness presentation contribution rating decision"],
    )
    findings = [
        "Standardized Decision Readiness follows the local DREAM paper's SEA-S style standardization into Summary, Strengths, Weaknesses, Questions, scores, and decision."
    ]
    if missing:
        findings.append(f"Missing standardization support: {', '.join(missing)}.")
    else:
        findings.append("The paper provides enough evidence to populate a standardized decision-ready review.")
    return DreamDimension("Standardized Decision Readiness", round(score, 2), findings, evidence)


def _strengths(
    section_hits: dict[str, int],
    lexical_index: LexicalIndex,
    dream_assessment: list[DreamDimension],
) -> list[str]:
    strengths: list[str] = []
    if section_hits["abstract"] > 0 and section_hits["introduction"] > 0:
        strengths.append("The paper states a recognizable research problem and motivation.")
    if section_hits["method"] >= 2:
        strengths.append("The paper provides a substantive description of its method or approach.")
    if section_hits["experiments"] >= 2:
        strengths.append("The paper includes empirical evaluation or results.")
    if section_hits["related_work"] > 0:
        strengths.append("The paper attempts to position itself against prior work.")
    if _dimension_score(dream_assessment, "Key-Information Coverage") >= 0.75:
        strengths.append("DREAM key-information coverage is strong across the main review requirements.")
    if _dimension_score(dream_assessment, "Reasoning Quality") >= 0.75:
        strengths.append("The paper presents a coherent reasoning chain from problem to method and evidence.")
    if _dimension_score(dream_assessment, "RMC Multi-Agent Coverage") >= 0.8:
        strengths.append("The paper has enough signals for summary, readability, methodology, contribution, and final-judgment agents.")
    if lexical_index.snapshot.vocabulary_size > 250:
        strengths.append("The document contains enough technical detail for a non-trivial review.")
    if not strengths:
        strengths.append("The submission has an identifiable topic, but the review found limited explicit support.")
    return strengths


def _weaknesses(
    section_hits: dict[str, int], text: str, dream_assessment: list[DreamDimension]
) -> list[str]:
    weaknesses: list[str] = []
    if section_hits["method"] == 0:
        weaknesses.append("The method is not described clearly enough to assess technical soundness.")
    if section_hits["experiments"] == 0:
        weaknesses.append("The submission lacks explicit experiments, evaluation, or result discussion.")
    if section_hits["limitations"] == 0:
        weaknesses.append("Limitations and failure modes are not discussed explicitly.")
    if section_hits["reproducibility"] == 0:
        weaknesses.append("Reproducibility details such as data, code, or implementation settings are sparse.")
    if _dimension_score(dream_assessment, "Factuality") < 0.6:
        weaknesses.append("DREAM factuality probes found weak support for at least one core review area.")
    if _dimension_score(dream_assessment, "Citation Integrity") < 0.5:
        weaknesses.append("Citation attribution or reference structure is weak under the DREAM assessment.")
    if _dimension_score(dream_assessment, "Domain Authoritativeness") < 0.5:
        weaknesses.append("Source-authority signals are sparse under the DREAM assessment.")
    if _dimension_score(dream_assessment, "Domain-Retrieved Evidence") < 0.5:
        weaknesses.append("Domain-retrieved evidence signals are weak under the local DREAM framework.")
    if _dimension_score(dream_assessment, "Reflective Memory Readiness") < 0.5:
        weaknesses.append("The paper gives limited cues for memory-guided correction of repeated review errors.")
    if len(text.split()) < 900:
        weaknesses.append("The document is short for a full paper, so several review judgments remain tentative.")
    return weaknesses or ["No major structural weakness was detected by the heuristic reviewer."]


def _questions(section_hits: dict[str, int], dream_assessment: list[DreamDimension]) -> list[str]:
    questions = [
        "What is the clearest evidence that the proposed approach improves over strong baselines?",
        "Which assumptions are most important for the method to work in practice?",
    ]
    if section_hits["limitations"] == 0:
        questions.append("What limitations or negative results should readers understand before applying the work?")
    if section_hits["reproducibility"] == 0:
        questions.append("Can the authors provide enough implementation detail to reproduce the main results?")
    if _dimension_score(dream_assessment, "Factuality") < 0.6:
        questions.append("Which central claims should be independently verified against external evidence?")
    if _dimension_score(dream_assessment, "Citation Integrity") < 0.5:
        questions.append("Can the authors strengthen attribution for claims that depend on prior work or external sources?")
    if _dimension_score(dream_assessment, "Domain-Retrieved Evidence") < 0.5:
        questions.append("Which external domain literature should be retrieved to ground the review more strongly?")
    if _dimension_score(dream_assessment, "Reflective Memory Readiness") < 0.5:
        questions.append("What likely reviewer mistakes should be stored as reflective-memory cues for future reviews?")
    return questions


def _score(section_hits: dict[str, int], chunk_count: int, weaknesses: list[str]) -> float:
    score = 0.25
    score += min(section_hits["abstract"], 1) * 0.08
    score += min(section_hits["introduction"], 2) * 0.05
    score += min(section_hits["method"], 4) * 0.07
    score += min(section_hits["experiments"], 4) * 0.07
    score += min(section_hits["related_work"], 2) * 0.04
    score += min(section_hits["limitations"], 2) * 0.04
    score += min(section_hits["reproducibility"], 3) * 0.03
    score += min(chunk_count, 8) * 0.01
    score -= max(0, len(weaknesses) - 1) * 0.04
    return min(1.0, max(0.0, score))


def _decision_from_score(score: float) -> str:
    if score >= 0.78:
        return "Accept"
    if score >= 0.62:
        return "Weak Accept"
    if score >= 0.48:
        return "Borderline"
    if score >= 0.34:
        return "Weak Reject"
    return "Reject"


def _summary(title: str, section_hits: dict[str, int], score: float, dream_score: float) -> str:
    present = [name.replace("_", " ") for name, hits in section_hits.items() if hits > 0]
    sections = ", ".join(present) if present else "few standard paper sections"
    return (
        f"'{title}' was reviewed with DREAM's agentic metrics protocol and a local evidence index. "
        f"The paper appears to cover {sections}. The blended review score is {score:.2f} "
        f"with DREAM metric score {dream_score:.2f}, so the initial judgment "
        "should be read as a disciplined first pass rather than a substitute for expert review."
    )


def _support_claims(
    strengths: list[str], weaknesses: list[str], dream_assessment: list[DreamDimension]
) -> list[str]:
    dream_claims = [
        finding
        for dimension in dream_assessment
        for finding in dimension.findings[1:2]
    ]
    return strengths[:4] + weaknesses[:4] + dream_claims[:3]


def _average_score(dimensions: list[DreamDimension]) -> float:
    if not dimensions:
        return 0.0
    return sum(dimension.score for dimension in dimensions) / len(dimensions)


def _dimension_score(dimensions: list[DreamDimension], name: str) -> float:
    for dimension in dimensions:
        if dimension.name == name:
            return dimension.score
    return 0.0


def _best_score(lexical_index: LexicalIndex, query: str) -> float:
    results = lexical_index.search(query, top_k=1)
    return results[0].score if results else 0.0


def _evidence_ids(lexical_index: LexicalIndex, query: str, top_k: int = 3) -> list[str]:
    return [result.chunk.id for result in lexical_index.search(query, top_k=top_k)]


def _merged_evidence_ids(lexical_index: LexicalIndex, queries: list[str], top_k: int = 2) -> list[str]:
    evidence: list[str] = []
    for query in queries:
        evidence.extend(_evidence_ids(lexical_index, query, top_k=top_k))
    return sorted(set(evidence))


def _harmonic_mean(left: float, right: float) -> float:
    if left <= 0 or right <= 0:
        return 0.0
    return (2 * left * right) / (left + right)


def _verification_note(supported: bool, evidence: list) -> str:
    if supported:
        best = evidence[0]
        return f"Best lexical support is {best.chunk.id} with score {best.score:.2f}."
    return "No sufficiently similar chunk was retrieved from the indexed paper."


def _downgrade(decision: str) -> str:
    index = DECISIONS.index(decision)
    return DECISIONS[max(0, index - 1)]


def _verification_rationale(unsupported: int, initial: str, adjusted: str) -> str:
    if unsupported == 0:
        return f"All tracked review claims had retrievable evidence, so the {initial} decision is preserved."
    if initial != adjusted:
        return (
            f"{unsupported} tracked claims lacked strong evidence, so the decision was adjusted "
            f"from {initial} to {adjusted}."
        )
    return f"{unsupported} tracked claim lacked strong evidence, but the initial {initial} decision is preserved."
