"""Keyword-overlap retrieval (algorithm A).

This is a classic lexical baseline: each FAQ is indexed by the stems of its
curated ``keywords`` plus the stems of its question and paraphrases. A query is
scored by weighted term overlap.

Scoring formula (documented for the evaluation chapter)
-------------------------------------------------------
::

    query_coverage = sum(weight of matched query terms) / number of query terms
    faq_coverage   = matched FAQ keyword terms / total FAQ keyword terms
    score          = 0.70 * query_coverage + 0.30 * faq_coverage

where a match against a curated FAQ keyword has weight 1.0 and a match that
only appears in the FAQ question/paraphrases has weight 0.6. The two components
balance recall (did we cover what the student asked?) against specificity (did
we match a meaningful share of the FAQ's own keywords?). The score is a
similarity in ``[0, 1]`` - it is not a probability.

Limitations
-----------
Pure lexical overlap cannot bridge vocabulary gaps: "When does the library
shut?" shares only "library" with the FAQ that mentions "closing hours", because
``shut`` and ``closing`` are different stems. That limitation is exactly what
the TF-IDF and semantic retrievers are evaluated against.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Mapping, Sequence

from core.preprocessing import ProcessedText, preprocess_text, unique_stems
from core.retrieval_result import RetrievalMatch, RetrievalResult, match_from_faq
from utils.config import settings
from utils.logger import get_logger

log = get_logger(__name__)

ALGORITHM_NAME = "keyword"

_KEYWORD_WEIGHT = 1.0
_TEXT_WEIGHT = 0.6
_QUERY_COVERAGE_WEIGHT = 0.7
_FAQ_COVERAGE_WEIGHT = 0.3


@dataclass(frozen=True)
class _IndexedFaq:
    """Precomputed stem sets for one FAQ."""

    faq: dict
    keyword_stems: frozenset[str]
    text_stems: frozenset[str]


class KeywordMatcher:
    """In-memory keyword-overlap index over the FAQ dataset."""

    def __init__(
        self,
        faqs: Sequence[Mapping],
        *,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> None:
        self._index: list[_IndexedFaq] = []
        self.top_k = top_k or settings.top_k
        self.threshold = (
            settings.keyword_threshold if threshold is None else float(threshold)
        )
        self.refresh(faqs)

    # -- Index management ---------------------------------------------------
    def refresh(self, faqs: Sequence[Mapping]) -> "KeywordMatcher":
        """Rebuild the index from FAQ records (called after admin edits)."""
        index: list[_IndexedFaq] = []
        for faq in faqs:
            keyword_stems: set[str] = set()
            for keyword in faq.get("keywords", []):
                keyword_stems |= unique_stems(str(keyword))

            text_stems: set[str] = set()
            for phrase in [faq.get("question", ""), *faq.get("paraphrases", [])]:
                text_stems |= unique_stems(str(phrase))

            index.append(
                _IndexedFaq(
                    faq=dict(faq),
                    keyword_stems=frozenset(keyword_stems),
                    # Do not double count curated keywords in the text set.
                    text_stems=frozenset(text_stems - keyword_stems),
                )
            )
        self._index = index
        log.debug("Keyword index built for %d FAQs", len(self._index))
        return self

    @property
    def size(self) -> int:
        return len(self._index)

    # -- Scoring ------------------------------------------------------------
    def _score(self, processed: ProcessedText, entry: _IndexedFaq) -> tuple[float, list[str]]:
        """Return ``(score, matched original query terms)`` for one FAQ."""
        terms = processed.keyword_terms
        if not terms:
            return 0.0, []

        matched_weight = 0.0
        matched_terms: list[str] = []
        matched_keyword_stems = 0

        for term in terms:
            if term in entry.keyword_stems:
                matched_weight += _KEYWORD_WEIGHT
                matched_keyword_stems += 1
                matched_terms.append(processed.original_for(term))
            elif term in entry.text_stems:
                matched_weight += _TEXT_WEIGHT
                matched_terms.append(processed.original_for(term))

        if matched_weight <= 0:
            return 0.0, []

        query_coverage = matched_weight / (len(terms) * _KEYWORD_WEIGHT)
        faq_coverage = (
            matched_keyword_stems / len(entry.keyword_stems)
            if entry.keyword_stems
            else 0.0
        )
        score = (
            _QUERY_COVERAGE_WEIGHT * query_coverage
            + _FAQ_COVERAGE_WEIGHT * faq_coverage
        )
        return min(1.0, round(score, 6)), matched_terms

    # -- Public API ---------------------------------------------------------
    def search(self, query: str, *, top_k: int | None = None) -> RetrievalResult:
        """Retrieve the best keyword matches for ``query``."""
        start = time.perf_counter()
        processed = preprocess_text(query or "")
        k = top_k or self.top_k

        if processed.is_empty:
            elapsed_ms = (time.perf_counter() - start) * 1000
            return RetrievalResult(
                query=str(query or ""),
                algorithm=ALGORITHM_NAME,
                matches=[],
                retrieval_time_ms=round(elapsed_ms, 3),
                threshold=self.threshold,
                details={"reason": "empty_query"},
            )

        scored: list[tuple[float, _IndexedFaq, list[str]]] = []
        for entry in self._index:
            score, matched_terms = self._score(processed, entry)
            if score > 0:
                scored.append((score, entry, matched_terms))

        scored.sort(key=lambda item: (-item[0], item[1].faq.get("id", "")))

        matches: list[RetrievalMatch] = []
        for rank, (score, entry, matched_terms) in enumerate(scored[:k], start=1):
            matches.append(
                match_from_faq(rank, entry.faq, score, matched_terms=matched_terms)
            )

        elapsed_ms = (time.perf_counter() - start) * 1000
        result = RetrievalResult(
            query=str(query or ""),
            algorithm=ALGORITHM_NAME,
            matches=matches,
            retrieval_time_ms=round(elapsed_ms, 3),
            threshold=self.threshold,
            details={
                "query_terms": list(processed.display_terms()),
                "candidates_scored": len(self._index),
            },
        )
        log.debug(
            "keyword | %r -> %s (%.2f) in %.3f ms",
            result.query,
            result.best.faq_id if result.best else None,
            result.best_score,
            result.retrieval_time_ms,
        )
        return result


def keyword_search(
    query: str,
    faqs: Sequence[Mapping],
    *,
    top_k: int | None = None,
    threshold: float | None = None,
) -> RetrievalResult:
    """One-shot helper that builds a matcher and searches (handy in tests).

    Prefer constructing :class:`KeywordMatcher` once in the application and
    reusing it; index building is cheap but not free.
    """
    return KeywordMatcher(faqs, top_k=top_k, threshold=threshold).search(query)
