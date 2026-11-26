"""Tests for semantic retrieval (Phase 5).

Pure-logic tests always run. Tests that need the MiniLM model are skipped -
not failed - when ``sentence-transformers`` or the model weights are unavailable,
so the suite stays green on a machine without torch installed.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import algorithms.semantic_search as semantic
from algorithms.semantic_search import (
    ALGORITHM_NAME,
    SemanticModelError,
    SemanticRetriever,
    cache_paths,
    faq_document_text,
    faqs_fingerprint,
    is_model_available,
    semantic_search,
)
from core.faq_store import load_faqs
from core.retrieval_result import RetrievalResult
from utils.config import settings


@pytest.fixture(scope="module")
def faqs():
    return load_faqs()


# ---------------------------------------------------------------------------
# Always-on tests (no model required)
# ---------------------------------------------------------------------------


class TestDocumentText:
    def test_includes_question_and_paraphrases(self) -> None:
        faq = {
            "question": "What are the library closing hours?",
            "keywords": ["library", "closing"],
            "paraphrases": ["When does the library shut?"],
        }
        text = faq_document_text(faq)
        assert text.startswith("What are the library closing hours?")
        assert "When does the library shut?" in text

    def test_question_only_record(self) -> None:
        assert faq_document_text({"question": "Is there a bus?"}) == "Is there a bus?"


class TestFingerprint:
    def test_stable_for_same_data(self, faqs) -> None:
        fingerprint = faqs_fingerprint(faqs, settings.embedding_model_name)
        assert fingerprint == faqs_fingerprint(faqs, settings.embedding_model_name)
        assert len(fingerprint) == 64

    def test_changes_with_model_name(self, faqs) -> None:
        assert faqs_fingerprint(faqs, "model-a") != faqs_fingerprint(faqs, "model-b")

    def test_changes_when_faq_text_edited(self, faqs) -> None:
        edited = [dict(faq) for faq in faqs]
        edited[0]["question"] = edited[0]["question"] + " (edited)"
        assert faqs_fingerprint(faqs, "m") != faqs_fingerprint(edited, "m")


class TestCachePaths:
    def test_inside_vector_db_directory(self) -> None:
        embeddings, meta = cache_paths()
        assert embeddings.parent == settings.vector_db_dir
        assert meta.parent == settings.vector_db_dir
        assert embeddings.name.endswith(".npy")


class TestGracefulDegradation:
    def test_search_reports_model_unavailable(self, faqs, monkeypatch) -> None:
        def boom(*args, **kwargs):
            raise SemanticModelError("model missing in test")

        monkeypatch.setattr(semantic, "load_model", boom)
        retriever = SemanticRetriever(faqs, use_cache=False)
        result = retriever.search("When does the library shut at night?")

        assert isinstance(result, RetrievalResult)
        assert result.algorithm == ALGORITHM_NAME == "semantic"
        assert result.matches == []
        assert result.details["reason"] == "model_unavailable"
        assert "model missing in test" in result.details["error"]
        assert retriever.is_ready is False
        assert retriever.load_error == "model missing in test"

    def test_build_index_raises_for_caller_that_wants_it(self, faqs, monkeypatch) -> None:
        monkeypatch.setattr(
            semantic, "load_model", lambda *a, **k: (_ for _ in ()).throw(SemanticModelError("nope"))
        )
        with pytest.raises(SemanticModelError):
            SemanticRetriever(faqs, use_cache=False).build_index()

    def test_empty_query_returns_no_matches(self, faqs) -> None:
        result = SemanticRetriever(faqs, use_cache=False).search("   ")
        assert result.matches == []
        assert result.details["reason"] == "empty_query"

    def test_model_availability_is_boolean(self) -> None:
        assert isinstance(is_model_available(), bool)


# ---------------------------------------------------------------------------
# Model-dependent tests (skipped when unavailable)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def retriever(faqs):
    if not is_model_available():
        pytest.skip("sentence-transformers is not installed")
    instance = SemanticRetriever(faqs)
    try:
        instance.build_index()
    except SemanticModelError as exc:  # model download blocked / offline
        pytest.skip(f"embedding model unavailable: {exc}")
    return instance


class TestSemanticIndex:
    def test_index_shape_and_normalisation(self, retriever) -> None:
        assert retriever.is_ready is True
        assert retriever.size == 100
        assert retriever.dimension == 384  # all-MiniLM-L6-v2
        norms = np.linalg.norm(retriever._embeddings, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)

    def test_cache_file_written_and_reused(self, retriever) -> None:
        assert retriever.embeddings_path.exists()
        meta = json.loads(retriever.meta_path.read_text(encoding="utf-8"))
        assert meta["model_name"] == settings.embedding_model_name
        assert meta["count"] == 100
        assert meta["dimension"] == 384

        cached = SemanticRetriever(retriever._faqs)
        cached.build_index()
        assert cached._loaded_from_cache is True
        assert np.allclose(cached._embeddings, retriever._embeddings, atol=1e-6)


class TestSemanticRetrieval:
    def test_result_contract(self, retriever) -> None:
        result = retriever.search("How can I get a duplicate ID card?")
        assert result.algorithm == "semantic"
        assert len(result.matches) <= 3
        assert [m.rank for m in result.matches] == list(range(1, len(result.matches) + 1))
        assert result.details["model_name"] == settings.embedding_model_name
        assert result.details["dimension"] == 384

    def test_scores_sorted_and_bounded(self, retriever) -> None:
        result = retriever.search("scholarship documents and deadline")
        scores = [m.score for m in result.matches]
        assert scores == sorted(scores, reverse=True)
        assert all(-1.0 <= score <= 1.0 for score in scores)

    def test_timing_is_measured(self, retriever) -> None:
        result = retriever.search("bus route timings")
        assert result.retrieval_time_ms > 0.0
        assert result.retrieval_time_ms < 30000

    def test_deterministic(self, retriever) -> None:
        query = "How do I correct my attendance record?"
        assert retriever.search(query).top_k_ids == retriever.search(query).top_k_ids

    def test_custom_top_k(self, retriever) -> None:
        assert len(retriever.search("library hours", top_k=1).matches) == 1

    def test_unrelated_query_not_confident(self, retriever) -> None:
        result = retriever.search("quantum chromodynamics and particle physics")
        assert result.is_confident is False

    def test_cross_vocabulary_synonym_query(self, retriever) -> None:
        """The case keyword/TF-IDF cannot solve: no shared content words."""
        result = retriever.search("Where can I study late in the evening?")
        assert result.best is not None
        assert result.best.category == "Library Timings"
        assert result.is_confident is True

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


class TestRefresh:
    def test_refresh_invalidates_embeddings(self, faqs) -> None:
        local = SemanticRetriever(faqs[:5], use_cache=False)
        local._embeddings = np.zeros((5, 3), dtype=np.float32)
        assert local.is_ready is True
        local.refresh(faqs)
        assert local.is_ready is False
        assert local.size == 100

    def test_one_shot_helper(self, faqs) -> None:
        if not is_model_available():
            pytest.skip("sentence-transformers is not installed")
        try:
            result = semantic_search("When does the library shut at night?", faqs)
        except SemanticModelError as exc:
            pytest.skip(f"embedding model unavailable: {exc}")
        if result.details.get("reason") == "model_unavailable":
            pytest.skip(f"embedding model unavailable: {result.details.get('error')}")
        assert result.best is not None
