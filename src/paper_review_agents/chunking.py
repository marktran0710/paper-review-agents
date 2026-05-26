from __future__ import annotations

import re

from paper_review_agents.models import Chunk, Document

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_'-]*")


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def chunk_document(
    document: Document, max_tokens: int = 220, overlap: int = 45
) -> list[Chunk]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap < 0 or overlap >= max_tokens:
        raise ValueError("overlap must be non-negative and smaller than max_tokens")

    chunks: list[Chunk] = []
    for page in document.pages:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page.text) if p.strip()]
        page_chunks = _chunk_paragraphs(paragraphs, max_tokens=max_tokens, overlap=overlap)
        for local_index, text in enumerate(page_chunks, start=1):
            tokens = tokenize(text)
            chunks.append(
                Chunk(
                    id=f"p{page.number:03d}-c{local_index:03d}",
                    text=text,
                    page_start=page.number,
                    page_end=page.number,
                    token_count=len(tokens),
                )
            )
    return chunks


def _chunk_paragraphs(paragraphs: list[str], max_tokens: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for paragraph in paragraphs:
        paragraph_tokens = tokenize(paragraph)
        if not paragraph_tokens:
            continue

        if current and current_tokens + len(paragraph_tokens) > max_tokens:
            chunks.append("\n\n".join(current))
            current = _overlap_tail(current, overlap)
            current_tokens = len(tokenize("\n\n".join(current)))

        if len(paragraph_tokens) > max_tokens:
            words = paragraph.split()
            start = 0
            while start < len(words):
                window = words[start : start + max_tokens]
                chunks.append(" ".join(window))
                start += max_tokens - overlap
            current = []
            current_tokens = 0
        else:
            current.append(paragraph)
            current_tokens += len(paragraph_tokens)

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def _overlap_tail(paragraphs: list[str], overlap_tokens: int) -> list[str]:
    if overlap_tokens == 0:
        return []

    selected: list[str] = []
    total = 0
    for paragraph in reversed(paragraphs):
        count = len(tokenize(paragraph))
        if selected and total + count > overlap_tokens:
            break
        selected.insert(0, paragraph)
        total += count
    return selected
