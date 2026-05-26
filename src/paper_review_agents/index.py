from __future__ import annotations

import math
from collections import Counter, defaultdict

from paper_review_agents.chunking import tokenize
from paper_review_agents.models import Chunk, PaperIndex, SearchResult


class LexicalIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._term_counts = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self._doc_freq: Counter[str] = Counter()
        for counts in self._term_counts:
            self._doc_freq.update(counts.keys())
        self._vectors = [self._tfidf(counts) for counts in self._term_counts]
        self._norms = [_norm(vector) for vector in self._vectors]
        self.snapshot = PaperIndex(chunks=chunks, vocabulary_size=len(self._doc_freq))

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        query_counts = Counter(tokenize(query))
        query_vector = self._tfidf(query_counts)
        query_norm = _norm(query_vector)
        if query_norm == 0:
            return []

        results: list[SearchResult] = []
        for chunk, vector, norm in zip(self.chunks, self._vectors, self._norms):
            if norm == 0:
                continue
            score = _dot(query_vector, vector) / (query_norm * norm)
            if score > 0:
                results.append(SearchResult(chunk=chunk, score=score))
        results.sort(key=lambda result: result.score, reverse=True)
        return results[:top_k]

    def _tfidf(self, counts: Counter[str]) -> dict[str, float]:
        total_docs = max(len(self.chunks), 1)
        vector: dict[str, float] = defaultdict(float)
        total_terms = sum(counts.values()) or 1
        for token, count in counts.items():
            tf = count / total_terms
            idf = math.log((1 + total_docs) / (1 + self._doc_freq[token])) + 1
            vector[token] = tf * idf
        return dict(vector)


def build_index(chunks: list[Chunk]) -> LexicalIndex:
    return LexicalIndex(chunks)


def _dot(left: dict[str, float], right: dict[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(token, 0.0) for token, value in left.items())


def _norm(vector: dict[str, float]) -> float:
    return math.sqrt(sum(value * value for value in vector.values()))
