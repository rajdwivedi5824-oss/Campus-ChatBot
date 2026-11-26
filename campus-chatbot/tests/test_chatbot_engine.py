"""Tests for the chatbot engine (Phase 6): thresholds, cascade, fallback, logging."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

import algorithms.semantic_search as semantic
from core.chatbot_engine import (
    ALGORITHMS,
    AUTO_MODE,
    CONVERSATION_COLUMNS,
    UNANSWERED_COLUMNS,
    ChatbotEngine,
)
from core.faq_store import load_faqs
from utils.config import FALLBACK_ANSWER, settings


@pytest.fixture(scope="module")
def faqs():
    return load_faqs()


@pytest.fixture()
def engine(faqs, tmp_path) -> ChatbotEngine:
    return ChatbotEngine(
        faqs,
        conversation_path=tmp_path / "conversations.csv",
        unanswered_path=tmp_path / "unanswered.csv",
        use_semantic_cache=True,
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class TestConstruction:
    def test_loads_dataset_and_defaults(self, engine) -> None:
        assert engine.faq_count == 100
        assert engine.default_algorithm == settings.default_algorithm == "semantic"
        assert engine.thresholds == {
            "keyword": settings.keyword_threshold,
            "tfidf": settings.tfidf_threshold,
            "semantic": settings.semantic_threshold,
        }

    def test_retrievers_are_lazy_and_cached(self, engine) -> None:
        assert engine._retrievers == {}
        first = engine.get_retriever("tfidf")
        assert engine.get_retriever("tfidf") is first
        assert engine.get_retriever("keyword").size == 100

    def test_invalid_algorithm_rejected(self, engine) -> None:
        with pytest.raises(ValueError):
            engine.ask("library hours", algorithm="magic")
        with pytest.raises(ValueError):
            ChatbotEngine(engine.faqs, default_algorithm="magic")

    def test_custom_thresholds_are_used(self, faqs, tmp_path) -> None:
        custom = ChatbotEngine(
            faqs,
            thresholds={"semantic": 0.9},
            log_conversations=False,
            conversation_path=tmp_path / "c.csv",
            unanswered_path=tmp_path / "u.csv",
        )
        assert custom.thresholds["semantic"] == 0.9
        assert custom.get_retriever("semantic").threshold == 0.9


class TestSingleAlgorithm:
    def test_explicit_algorithm_answers(self, engine) -> None:
        answer = engine.ask("When does the library shut at night?", algorithm="tfidf")
        assert answer.is_fallback is False
        assert answer.resolved_algorithm == "tfidf"
        assert answer.faq_id == "FAQ011"
        assert answer.answer == next(
            f["answer"] for f in engine.faqs if f["id"] == "FAQ011"
        )
        assert answer.score >= engine.thresholds["tfidf"]

    def test_default_algorithm_is_used(self, engine) -> None:
        answer = engine.ask("How do I replace a lost student ID card?")
        assert answer.requested_algorithm == "semantic"
        assert answer.resolved_algorithm == "semantic"
        assert answer.faq_id == "FAQ032"

    def test_low_score_falls_back_even_for_explicit_algorithm(self, engine) -> None:
        answer = engine.ask("quantum chromodynamics lecture", algorithm="keyword")
        assert answer.is_fallback is True
        assert answer.answer == FALLBACK_ANSWER
        assert answer.match is None
        assert answer.faq_id is None
        assert len(answer.attempts) == 1


class TestAutoCascade:
    def test_auto_uses_semantic_when_confident(self, engine) -> None:
        answer = engine.ask("How is CGPA calculated?", algorithm=AUTO_MODE)
        assert answer.resolved_algorithm == "semantic"
        assert len(answer.attempts) == 1
        assert answer.attempts[0]["is_confident"] is True

    def test_auto_falls_to_tfidf_when_semantic_below_threshold(self, faqs, tmp_path) -> None:
        engine = ChatbotEngine(
            faqs,
            thresholds={"semantic": 0.999, "tfidf": 0.20, "keyword": 0.99},
            log_conversations=False,
            conversation_path=tmp_path / "c.csv",
            unanswered_path=tmp_path / "u.csv",
        )
        answer = engine.ask("When does the library shut at night?", algorithm=AUTO_MODE)
        assert answer.resolved_algorithm == "tfidf"
        assert [a["algorithm"] for a in answer.attempts] == ["semantic", "tfidf"]
        assert answer.attempts[0]["is_confident"] is False
        assert answer.attempts[1]["is_confident"] is True

    def test_auto_falls_to_keyword_when_both_others_fail(self, faqs, tmp_path) -> None:
        engine = ChatbotEngine(
            faqs,
            thresholds={"semantic": 0.999, "tfidf": 0.999, "keyword": 0.30},
            log_conversations=False,
            conversation_path=tmp_path / "c.csv",
            unanswered_path=tmp_path / "u.csv",
        )
        answer = engine.ask("lost student id card replacement", algorithm=AUTO_MODE)
        assert answer.resolved_algorithm == "keyword"
        assert [a["algorithm"] for a in answer.attempts] == ["semantic", "tfidf", "keyword"]

    def test_auto_returns_fallback_when_nothing_is_confident(self, faqs, tmp_path) -> None:
        engine = ChatbotEngine(
            faqs,
            thresholds={"semantic": 0.999, "tfidf": 0.999, "keyword": 0.999},
            log_conversations=False,
            conversation_path=tmp_path / "c.csv",
            unanswered_path=tmp_path / "u.csv",
        )
        answer = engine.ask("When does the library shut at night?", algorithm=AUTO_MODE)
        assert answer.is_fallback is True
        assert answer.answer == FALLBACK_ANSWER
        assert answer.resolved_algorithm is None
        assert len(answer.attempts) == 3
        assert all(attempt["is_confident"] is False for attempt in answer.attempts)

    def test_blank_query_never_reaches_a_retriever(self, engine) -> None:
        answer = engine.ask("   ", algorithm=AUTO_MODE)
        assert answer.is_fallback is True
        assert answer.attempts == []
        assert answer.answer == FALLBACK_ANSWER


class TestTiming:
    def test_response_time_recorded(self, engine) -> None:
        answer = engine.ask("bus pass application", algorithm="keyword")
        assert answer.response_time_ms > 0
        assert answer.response_time_ms >= answer.retrieval_time_ms >= 0

    def test_timestamp_and_query_id_present(self, engine) -> None:
        answer = engine.ask("hostel mess timings", algorithm="tfidf")
        assert answer.timestamp.endswith("Z") or "T" in answer.timestamp
        assert answer.query_id
        assert len(answer.query_id) >= 8


class TestLogging:
    def test_answered_query_written_with_schema(self, engine, tmp_path) -> None:
        engine.ask("When does the library shut at night?", algorithm="tfidf")
        rows = read_rows(tmp_path / "conversations.csv")
        assert len(rows) == 1
        assert tuple(rows[0].keys()) == CONVERSATION_COLUMNS
        assert rows[0]["faq_id"] == "FAQ011"
        assert rows[0]["resolved_algorithm"] == "tfidf"
        assert rows[0]["is_fallback"] == "False"
        assert float(rows[0]["score"]) > 0
        assert float(rows[0]["response_time_ms"]) > 0
        assert not (tmp_path / "unanswered.csv").exists()

    def test_unanswered_query_written_with_schema(self, engine, tmp_path) -> None:
        engine.ask("quantum chromodynamics lecture", algorithm="keyword")
        rows = read_rows(tmp_path / "unanswered.csv")
        assert len(rows) == 1
        assert tuple(rows[0].keys()) == UNANSWERED_COLUMNS
        assert rows[0]["query"] == "quantum chromodynamics lecture"
        assert float(rows[0]["best_score"]) >= 0
        assert not (tmp_path / "conversations.csv").exists()

    def test_rows_accumulate(self, engine, tmp_path) -> None:
        engine.ask("bus pass application", algorithm="keyword")
        engine.ask("library closing hours", algorithm="keyword")
        assert len(read_rows(tmp_path / "conversations.csv")) == 2

    def test_logging_can_be_disabled(self, faqs, tmp_path) -> None:
        engine = ChatbotEngine(
            faqs,
            log_conversations=False,
            conversation_path=tmp_path / "c.csv",
            unanswered_path=tmp_path / "u.csv",
        )
        engine.ask("bus pass application", algorithm="keyword")
        assert not (tmp_path / "c.csv").exists()

    def test_outdated_schema_is_rotated(self, engine, tmp_path) -> None:
        path = tmp_path / "conversations.csv"
        path.write_text("old_column\nvalue\n", encoding="utf-8")
        engine.ask("bus pass application", algorithm="keyword")
        assert list(tmp_path.glob("conversations_backup_*.csv"))
        rows = read_rows(path)
        assert tuple(rows[0].keys()) == CONVERSATION_COLUMNS


class TestSemanticUnavailable:
    def test_auto_cascade_survives_missing_model(self, faqs, tmp_path, monkeypatch) -> None:
        def boom(*args, **kwargs):
            raise semantic.SemanticModelError("no model in test")

        monkeypatch.setattr(semantic, "load_model", boom)
        engine = ChatbotEngine(
            faqs,
            thresholds={"semantic": 0.45, "tfidf": 0.25, "keyword": 0.35},
            conversation_path=tmp_path / "c.csv",
            unanswered_path=tmp_path / "u.csv",
            use_semantic_cache=False,
        )
        answer = engine.ask("When does the library shut at night?", algorithm=AUTO_MODE)
        assert answer.semantic_unavailable is True
        assert answer.resolved_algorithm in {"tfidf", "keyword"}
        assert answer.is_fallback is False
        assert answer.attempts[0]["reason"] == "model_unavailable"

        # The failure is remembered: the next call skips semantic entirely.
        second = engine.ask("bus pass application", algorithm=AUTO_MODE)
        assert second.attempts[0]["algorithm"] != "semantic" or second.attempts[0][
            "reason"
        ] == "model_unavailable"


class TestRefresh:
    def test_refresh_rebuilds_indexes(self, engine, faqs) -> None:
        engine.get_retriever("keyword")
        engine.refresh_faqs(faqs[:5])  # FAQ001-FAQ005: hostel only
        assert engine.faq_count == 5
        assert engine._retrievers == {}

        # A hostel question still resolves and now cannot reach a bus FAQ.
        answer = engine.ask("hostel mess timings", algorithm="keyword")
        assert answer.faq_id == "FAQ003"
        assert engine.get_retriever("keyword").size == 5

        bus = engine.ask("bus pass application", algorithm="keyword")
        assert bus.is_fallback is True
