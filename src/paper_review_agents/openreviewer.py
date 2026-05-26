from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from paper_review_agents.agents import (
    _average_score,
    _dream_assessment,
    _section_hits,
)
from paper_review_agents.index import LexicalIndex
from paper_review_agents.models import PaperQAResult, ReviewDraft

OPENREVIEWER_MODEL = "maxidl/Llama-OpenReviewer-8B"

OPENREVIEWER_SYSTEM_PROMPT = """You are an expert AI conference reviewer.
Review the paper critically and constructively. Evaluate the objective, technical
soundness, evidence, significance, reproducibility, and limitations. Return only
a markdown review using the requested sections."""

OPENREVIEWER_REVIEW_TEMPLATE = """## Summary
Briefly summarize the paper and its claimed contributions.

## Soundness
Give a 1-4 rating and explain whether the technical claims are supported.

## Presentation
Give a 1-4 rating and explain clarity, organization, and relation to prior work.

## Contribution
Give a 1-4 rating and explain novelty and significance.

## Strengths
List substantive strengths.

## Weaknesses
List substantive weaknesses.

## Questions
List questions and suggestions for the authors.

## Flag For Ethics Review
State whether an ethics review is needed.

## Details Of Ethics Concerns
Provide details if relevant.

## Rating
Give an overall score using the ICLR-style scale: 1, 3, 5, 6, 8, or 10.
"""


class OpenReviewerUnavailableError(RuntimeError):
    """Raised when the OpenReviewer backend cannot be used."""


class OpenReviewerClient(Protocol):
    def generate_review(self, paper_text: str, review_template: str) -> str:
        ...


@dataclass
class OpenAICompatibleOpenReviewerClient:
    endpoint: str
    model: str = OPENREVIEWER_MODEL
    timeout_seconds: int = 120

    def generate_review(self, paper_text: str, review_template: str) -> str:
        url = self.endpoint.rstrip("/") + "/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": create_openreviewer_messages(paper_text, review_template),
            "temperature": 0.6,
            "top_p": 0.9,
            "max_tokens": 4096,
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            raise OpenReviewerUnavailableError(f"OpenReviewer endpoint failed: {exc}") from exc
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise OpenReviewerUnavailableError("OpenReviewer endpoint returned an unexpected response.") from exc


@dataclass
class TransformersOpenReviewerClient:
    model: str = OPENREVIEWER_MODEL
    max_new_tokens: int = 4096

    def generate_review(self, paper_text: str, review_template: str) -> str:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise OpenReviewerUnavailableError(
                "OpenReviewer local inference requires optional dependencies. "
                "Install with: pip install -e \".[openreviewer]\""
            ) from exc

        tokenizer = AutoTokenizer.from_pretrained(self.model)
        model = AutoModelForCausalLM.from_pretrained(
            self.model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        inputs = tokenizer.apply_chat_template(
            create_openreviewer_messages(paper_text, review_template),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
        )
        generated = outputs[0][inputs["input_ids"].shape[-1] :]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()


class OpenReviewerReviewerAgent:
    def __init__(
        self,
        client: OpenReviewerClient | None = None,
        review_template: str = OPENREVIEWER_REVIEW_TEMPLATE,
        endpoint: str | None = None,
        model: str = OPENREVIEWER_MODEL,
    ) -> None:
        self.review_template = review_template
        self.client = client or _default_client(endpoint=endpoint, model=model)

    def run(self, paper: PaperQAResult, lexical_index: LexicalIndex) -> ReviewDraft:
        generated = self.client.generate_review(paper.document.text, self.review_template)
        parsed = parse_openreviewer_markdown(generated)
        section_hits = _section_hits(paper.document.text)
        dream_assessment = _dream_assessment(section_hits, paper.document.text, lexical_index)
        rating = parsed.rating or 5
        preliminary_decision = _decision_from_openreviewer_rating(rating)
        confidence = _confidence_from_rating(rating)
        strengths = parsed.strengths or ["OpenReviewer generated a review but no strengths section was parsed."]
        weaknesses = parsed.weaknesses or ["OpenReviewer generated a review but no weaknesses section was parsed."]
        questions = parsed.questions or ["No author questions were parsed from the OpenReviewer output."]
        summary = _summary_from_openreviewer(paper.document.title, parsed.summary, rating, dream_assessment)
        support_claims = strengths[:4] + weaknesses[:4] + questions[:2]
        return ReviewDraft(
            summary=summary,
            strengths=strengths,
            weaknesses=weaknesses,
            questions=questions,
            preliminary_decision=preliminary_decision,
            confidence=confidence,
            support_claims=support_claims,
            dream_assessment=dream_assessment,
        )


@dataclass
class ParsedOpenReviewerReview:
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    questions: list[str]
    rating: int | None


def create_openreviewer_messages(paper_text: str, review_template: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": OPENREVIEWER_SYSTEM_PROMPT + "\n\n# Review Template\n" + review_template,
        },
        {"role": "user", "content": "Review the following paper:\n\n" + paper_text},
    ]


def parse_openreviewer_markdown(markdown: str) -> ParsedOpenReviewerReview:
    sections = _markdown_sections(markdown)
    return ParsedOpenReviewerReview(
        summary=_clean_text(sections.get("summary", "")),
        strengths=_list_items(sections.get("strengths", "")),
        weaknesses=_list_items(sections.get("weaknesses", "")),
        questions=_list_items(sections.get("questions", "")),
        rating=_parse_rating(sections.get("rating", "")),
    )


def _default_client(endpoint: str | None, model: str) -> OpenReviewerClient:
    endpoint = endpoint or os.environ.get("OPENREVIEWER_ENDPOINT")
    if endpoint:
        return OpenAICompatibleOpenReviewerClient(endpoint=endpoint, model=model)
    return TransformersOpenReviewerClient(model=model)


def _markdown_sections(markdown: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in markdown.splitlines():
        match = re.match(r"^#{1,3}\s+(.+?)\s*$", line)
        if match:
            current = _normalize_heading(match.group(1))
            sections.setdefault(current, [])
            continue
        if current:
            sections[current].append(line)
    return {heading: "\n".join(lines).strip() for heading, lines in sections.items()}


def _normalize_heading(heading: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", heading.lower()).strip()


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _list_items(text: str) -> list[str]:
    items: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        item = re.sub(r"^[-*]\s+", "", stripped)
        item = re.sub(r"^[0-9]+[.)]\s+", "", item)
        items.append(item)
    if not items and text.strip():
        return [_clean_text(text)]
    return items


def _parse_rating(text: str) -> int | None:
    match = re.search(r"\b(10|8|6|5|3|1)\b", text)
    return int(match.group(1)) if match else None


def _decision_from_openreviewer_rating(rating: int) -> str:
    if rating >= 8:
        return "Accept"
    if rating == 6:
        return "Weak Accept"
    if rating == 5:
        return "Borderline"
    if rating == 3:
        return "Weak Reject"
    return "Reject"


def _confidence_from_rating(rating: int) -> float:
    if rating in {1, 10}:
        return 0.85
    if rating in {3, 8}:
        return 0.75
    return 0.65


def _summary_from_openreviewer(
    title: str, summary: str, rating: int, dream_assessment: list
) -> str:
    dream_score = _average_score(dream_assessment)
    base = summary or f"OpenReviewer generated a structured review for '{title}'."
    return (
        f"{base} OpenReviewer overall rating: {rating}. "
        f"DREAM metric score from local verification context: {dream_score:.2f}."
    )
