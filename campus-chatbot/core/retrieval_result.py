"""Uniform result types returned by every retrieval algorithm.

All three retrievers (keyword, TF-IDF, semantic) return a :class:`RetrievalResult`
holding ranked :class:`RetrievalMatch` objects. Because the shape is identical,
the chatbot engine, comparison page, evaluation framework and conversation log
can handle any algorithm without special cases.

Scores are **similarity values**, not calibrated probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass
class RetrievalMatch:
    """One ranked FAQ candidate."""

    rank: int
    faq_id: str
    question: str
    answer: str
    category: str
    score: float
    matched_terms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "faq_id": self.faq_id,
            "question": self.question,
            "answer": self.answer,
            "category": self.category,
            "score": self.score,
            "matched_terms": list(self.matched_terms),
        }


def match_from_faq(
    rank: int,
    faq: Mapping[str, Any],
    score: float,
    matched_terms: list[str] | None = None,
) -> RetrievalMatch:
    """Build a :class:`RetrievalMatch` from a normalised FAQ record."""
    return RetrievalMatch(
        rank=rank,
        faq_id=str(faq.get("id", "")),
        question=str(faq.get("question", "")),
        answer=str(faq.get("answer", "")),
        category=str(faq.get("category", "")),
        score=float(score),
        matched_terms=list(matched_terms or []),
    )


@dataclass
class RetrievalResult:
    """Ranked output of one retrieval call."""

    query: str
    algorithm: str
    matches: list[RetrievalMatch] = field(default_factory=list)
    retrieval_time_ms: float = 0.0
    threshold: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    # --- Convenience -------------------------------------------------------
    @property
    def best(self) -> RetrievalMatch | None:
        """Highest scoring match, or ``None`` when nothing was retrieved."""
        return self.matches[0] if self.matches else None

    @property
    def best_score(self) -> float:
        return self.best.score if self.best else 0.0

    @property
    def is_confident(self) -> bool:
        """Whether the best score clears this algorithm's threshold."""
        return self.best is not None and self.best_score >= self.threshold

    @property
    def top_k_ids(self) -> list[str]:
        return [match.faq_id for match in self.matches]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "algorithm": self.algorithm,
            "retrieval_time_ms": self.retrieval_time_ms,
            "threshold": self.threshold,
            "is_confident": self.is_confident,
            "matches": [match.to_dict() for match in self.matches],
            "details": dict(self.details),
        }


def empty_result(
    query: str, algorithm: str, threshold: float, reason: str = ""
) -> RetrievalResult:
    """Return a no-match result without raising (used for blank queries)."""
    return RetrievalResult(
        query=query,
        algorithm=algorithm,
        matches=[],
        threshold=threshold,
        details={"reason": reason} if reason else {},
    )
