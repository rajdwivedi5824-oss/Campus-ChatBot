"""Tests for TF-IDF cosine retrieval (Phase 4) on the real dataset."""

from __future__ import annotations

import pytest

from algorithms.tfidf_retrieval import (
    ALGORITHM_NAME,
    TfidfRetriever,
    build_document,
    tfidf_search,
)
from core.faq_store import load_faqs
from core.retrieval_result import RetrievalResult
from utils.config import settings


@pytest.fixture(scope="module")
def faqs():
    return load_faqs()


@pytest.fixture(scope="module")
def retriever(faqs):
    return TfidfRetriever(faqs, top_k=3)


class TestConfiguration:
    def test_vectorizer_uses_project_settings(self, retriever) -> None:
        vectorizer = retriever._vectorizer
        assert vectorizer is not None
        assert vectorizer.ngram_range == settings.tfidf_ngram_range == (1, 2)
        assert vectorizer.sublinear_tf is settings.tfidf_sublinear_tf is True
        assert vectorizer.max_features == settings.tfidf_max_features == 5000
        assert vectorizer.stop_words == settings.tfidf_stop_words == "english"
        assert vectorizer.min_df == settings.tfidf_min_df

    def test_threshold_defaults_to_tfidf_setting(self, retriever) -> None:
        assert retriever.threshold == settings.tfidf_threshold == 0.25

    def test_documents_include_keywords_twice_and_no_answer(self) -> None:
        faq = {
            "id": "FAQX",
            "question": "Is the lab open?",
            "answer": "UNIQUE_ANSWER_TOKEN inside the answer",
            "keywords": ["lab", "timing"],
            "paraphrases": ["lab hours please"],
        }
        document = build_document(faq)
        assert document.count("lab timing") == 2
        assert "UNIQUE_ANSWER_TOKEN" not in document


class TestIndex:
    def test_index_covers_every_faq(self, faqs, retriever) -> None:
        assert retriever.size == len(faqs) == 100
        assert retriever.is_ready is True
        assert retriever.vocabulary_size > 500

    def test_refresh_rebuilds_index(self, faqs) -> None:
        local = TfidfRetriever(faqs)
        before = local.vocabulary_size
        local.refresh(faqs[:10])
        assert local.size == 10
        assert local.vocabulary_size != before

    def test_empty_faq_list_is_handled(self) -> None:
        empty = TfidfRetriever([])
        assert empty.is_ready is False
        assert empty.size == 0
        result = empty.search("library hours")
        assert result.matches == []
        assert result.details["reason"] == "empty_index"


class TestRetrieval:
    def test_result_contract(self, retriever) -> None:
        result = retriever.search("hostel mess dinner timing")
        assert isinstance(result, RetrievalResult)
        assert result.algorithm == ALGORITHM_NAME == "tfidf"
        assert len(result.matches) <= 3
        assert [m.rank for m in result.matches] == list(
            range(1, len(result.matches) + 1)
        )

    def test_scores_sorted_and_bounded(self, retriever) -> None:
        result = retriever.search("scholarship application deadline documents")
        scores = [m.score for m in result.matches]
        assert scores == sorted(scores, reverse=True)
        assert all(0.0 < score <= 1.0 for score in scores)

    def test_timing_is_measured(self, retriever) -> None:
        result = retriever.search("bus pass application")
        assert result.retrieval_time_ms >= 0.0
        assert result.retrieval_time_ms < 5000

    def test_deterministic(self, retriever) -> None:
        first = retriever.search("revaluation of answer script")
        second = retriever.search("revaluation of answer script")
        assert first.top_k_ids == second.top_k_ids
        assert [m.score for m in first.matches] == [m.score for m in second.matches]

    def test_empty_query(self, retriever) -> None:
        result = retriever.search("   ")
        assert result.matches == []
        assert result.details["reason"] == "empty_query"

    def test_unrelated_query_below_threshold(self, retriever) -> None:
        result = retriever.search("quantum chromodynamics lecture")
        assert result.is_confident is False

    def test_custom_top_k(self, retriever) -> None:
        assert len(retriever.search("library", top_k=1).matches) == 1
        assert len(retriever.search("library", top_k=5).matches) <= 5

    def test_shared_terms_explains_match(self, retriever) -> None:
        result = retriever.search("When does the library shut?")
        assert result.best is not None
        assert "library" in result.best.matched_terms

    def test_similarity_breakdown(self, retriever) -> None:
        breakdown = retriever.similarity_breakdown(
            "When does the library shut?", "FAQ011"
        )
        assert breakdown
        assert list(breakdown.values()) == sorted(
            breakdown.values(), reverse=True
        )
        assert any("library" in term for term in breakdown)
        assert retriever.similarity_breakdown("library", "NOPE") == {}


class TestKnownQueries:
    @pytest.mark.parametrize(
        "query, expected_id",
        [
            ("When does the library shut at night?", "FAQ011"),
            ("At what time is dinner served in the hostel mess?", "FAQ003"),
            ("How do I replace a lost student ID card?", "FAQ032"),
            ("I was present but marked absent, how do I fix it?", "FAQ065"),
            ("How is CGPA calculated?", "FAQ085"),
            ("I cannot log in to the student portal, how do I reset my password?", "FAQ098"),
        ],
    )
    def test_paraphrases_hit_expected_faq(self, retriever, query, expected_id) -> None:
        result = retriever.search(query)
        assert result.best is not None
        assert result.best.faq_id == expected_id
        assert result.is_confident is True

    @pytest.mark.parametrize("index", [0, 11, 36, 61, 84, 97])
    def test_exact_question_retrieves_itself(self, faqs, retriever, index) -> None:
        faq = faqs[index]
        result = retriever.search(faq["question"])
        assert result.best is not None
        assert result.best.faq_id == faq["id"]


class TestOneShotHelper:
    def test_helper_matches_instance(self, faqs, retriever) -> None:
        query = "bonafide certificate for bank"
        assert tfidf_search(query, faqs).best.faq_id == retriever.search(query).best.faq_id
