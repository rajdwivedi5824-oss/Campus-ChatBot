"""Tests for the shared preprocessing pipeline (Phase 3)."""

from __future__ import annotations

from core.preprocessing import (
    ProcessedText,
    normalize_text,
    preprocess_text,
    remove_stopwords,
    stem,
    stems_from_phrase,
    tokenize,
    unique_stems,
)


class TestNormalisation:
    def test_lowercases_and_strips_punctuation(self) -> None:
        assert normalize_text("  When does the LIBRARY shut?!! ") == "when does the library shut"

    def test_collapses_whitespace(self) -> None:
        assert normalize_text("hostel   complaint\n\tform") == "hostel complaint form"

    def test_empty_input(self) -> None:
        assert normalize_text("") == ""
        assert tokenize("") == []

    def test_keeps_numbers_and_alphanumerics(self) -> None:
        assert normalize_text("Library closes at 10 PM.") == "library closes at 10 pm"
        assert tokenize("attendance is 75%") == ["attendance", "is", "75"]


class TestTokenisation:
    def test_tokenizes_sentence(self) -> None:
        assert tokenize("How do I pay my fees online?") == [
            "how",
            "do",
            "i",
            "pay",
            "my",
            "fees",
            "online",
        ]

    def test_removes_stopwords(self) -> None:
        tokens = tokenize("How do I pay my fees online?")
        assert remove_stopwords(tokens) == ["pay", "fees", "online"]

    def test_removes_conversation_fillers(self) -> None:
        tokens = tokenize("Please tell me the library timing")
        assert "please" not in remove_stopwords(tokens)
        assert "library" in remove_stopwords(tokens)


class TestStemming:
    def test_plural_and_verb_forms_agree(self) -> None:
        assert stem("books") == stem("book")
        assert stem("timings") == stem("timing")
        assert stem("closes") == stem("closed") == stem("closing")
        assert stem("libraries") == stem("library")

    def test_short_tokens_and_numbers_unchanged(self) -> None:
        assert stem("bus") == "bus"
        assert stem("75") == "75"
        assert stem("fee") == "fee"

    def test_stemming_is_idempotent_for_common_words(self) -> None:
        for word in ("hostel", "library", "scholarship", "attendance"):
            assert stem(stem(word)) == stem(word)


class TestProcessedText:
    def test_pipeline_fields(self) -> None:
        processed = preprocess_text("When does the library shut at night?")
        assert isinstance(processed, ProcessedText)
        assert processed.normalized.startswith("when does")
        assert "the" not in processed.content_tokens
        assert len(processed.stems) == len(processed.content_tokens)
        assert "library" in processed.keyword_terms

    def test_keyword_terms_are_unique_and_ordered(self) -> None:
        processed = preprocess_text("library library hours library")
        assert processed.keyword_terms == ("library", "hour")

    def test_display_terms_returns_original_words(self) -> None:
        processed = preprocess_text("libraries closing")
        assert set(processed.display_terms()) == {"libraries", "closing"}

    def test_filler_only_query_is_empty(self) -> None:
        assert preprocess_text("please thank you").is_empty

    def test_phrase_helpers(self) -> None:
        assert stems_from_phrase("closing hours") == ["clos", "hour"]
        assert unique_stems("library, books") == {"library", "book"}
