"""Tests for keyword-overlap retrieval (Phase 3) against the real dataset."""

from __future__ import annotations

import pytest

from algorithms.keyword_matching import KeywordMatcher, keyword_search
from core.faq_store import load_faqs
from core.retrieval_result import RetrievalResult


@pytest.fixture(scope="module")
def faqs():
    return load_faqs()


@pytest.fixture(scope="module")
def matcher(faqs):
    return KeywordMatcher(faqs, top_k=3)


class TestIndexing:
    def test_index_covers_every_faq(self, faqs, matcher) -> None:
        assert matcher.size == len(faqs) == 100

    def test_refresh_after_new_record(self, faqs) -> None:
        # A private matcher instance: tests must not mutate the shared fixture.
        local = KeywordMatcher(faqs)
        assert local.size == 100

        extra = {
            "id": "FAQ999",
            "category": "Library Timings",
            "question": "Is there a book drop box?",
            "answer": "Yes, near the main gate.",
            "keywords": ["drop box", "return"],
            "paraphrases": ["Where can I leave returned books?"],
        }
        local.refresh([extra])
        assert local.size == 1
        assert local.search("book drop box").best.faq_id == "FAQ999"


class TestRetrieval:
    def test_returns_ranked_top_k(self, matcher) -> None:
        result = matcher.search("library book borrowing limit")
        assert isinstance(result, RetrievalResult)
        assert result.algorithm == "keyword"
        assert 1 <= len(result.matches) <= 3
        assert [m.rank for m in result.matches] == list(range(1, len(result.matches) + 1))
        scores = [m.score for m in result.matches]
        assert scores == sorted(scores, reverse=True)

    def test_paraphrased_library_query(self, matcher) -> None:
        result = matcher.search("When does the library shut at night?")
        assert result.best is not None
        assert result.best.faq_id == "FAQ011"
        assert result.best.score >= result.threshold
        assert result.is_confident is True

    def test_matched_terms_are_reported(self, matcher) -> None:
        result = matcher.search("At what time is dinner served in the hostel mess?")
        assert result.best.faq_id == "FAQ003"
        assert {"dinner", "hostel", "mess"} <= set(result.best.matched_terms)

    def test_retrieval_time_is_measured(self, matcher) -> None:
        result = matcher.search("scholarship application deadline")
        assert result.retrieval_time_ms >= 0.0
        assert result.retrieval_time_ms < 5000

    def test_low_overlap_query_stays_below_threshold(self, matcher) -> None:
        result = matcher.search("quantum chromodynamics lecture")
        assert result.best_score < result.threshold
        assert result.is_confident is False

    def test_empty_query_returns_no_matches(self, matcher) -> None:
        result = matcher.search("   ")
        assert result.matches == []
        assert result.best is None
        assert result.details["reason"] == "empty_query"

    def test_filler_only_query_returns_no_matches(self, matcher) -> None:
        result = matcher.search("please thank you")
        assert result.matches == []

    def test_results_are_deterministic(self, matcher) -> None:
        first = matcher.search("hostel room change")
        second = matcher.search("hostel room change")
        assert first.top_k_ids == second.top_k_ids
        assert [m.score for m in first.matches] == [m.score for m in second.matches]

    def test_custom_threshold_is_respected(self, faqs) -> None:
        strict = KeywordMatcher(faqs, threshold=0.99)
        result = strict.search("When does the library shut at night?")
        assert result.threshold == 0.99
        assert result.is_confident is False


class TestOneShotHelper:
    def test_keyword_search_matches_matcher_output(self, faqs, matcher) -> None:
        query = "How do I replace a lost ID card?"
        assert keyword_search(query, faqs).best.faq_id == matcher.search(query).best.faq_id

    def test_scores_are_normalised(self, matcher) -> None:
        result = matcher.search("hostel mess dinner timing hostel mess")
        for match in result.matches:
            assert 0.0 <= match.score <= 1.0
