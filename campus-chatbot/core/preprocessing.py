"""Text preprocessing shared by the keyword and TF-IDF retrievers.

The semantic retriever deliberately does **not** use aggressive normalisation
(transformer models were trained on natural sentences), but it still uses
:func:`normalize_text` for logging and exact duplicate detection.

Pipeline
--------
lowercase -> punctuation/whitespace normalisation -> tokenisation ->
stopword removal -> light rule-based stemming -> unique keyword terms

The stemmer is intentionally conservative: it only removes common English
suffixes so that surface variants such as ``timings``/``timing``/``time`` and
``closes``/``closed``/``closing`` collapse to a shared form. It is *not* a full
linguistic stemmer and does not try to be one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ---------------------------------------------------------------------------
# Vocabulary resources
# ---------------------------------------------------------------------------

#: Conversation fillers that carry no retrieval signal. Kept small on purpose:
#: removing content words such as "college" or "university" would hurt matching.
EXTRA_STOPWORDS: frozenset[str] = frozenset(
    {
        "please",
        "kindly",
        "hello",
        "hi",
        "hey",
        "thanks",
        "thank",
        "sir",
        "madam",
        "tell",
        "know",
        "want",
        "need",
        "give",
        "provide",
        "information",
        "info",
        "query",
        "question",
    }
)

STOPWORDS: frozenset[str] = frozenset(ENGLISH_STOP_WORDS) | EXTRA_STOPWORDS

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")

_MIN_STEM_LENGTH = 4


# ---------------------------------------------------------------------------
# Basic normalisation
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Lowercase, replace punctuation with spaces and collapse whitespace.

    >>> normalize_text("  When does the LIBRARY shut?!! ")
    'when does the library shut'
    """
    if not text:
        return ""
    lowered = str(text).lower()
    # Keep apostrophes inside words meaningful ("don't" -> "dont" after removal).
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def tokenize(text: str) -> list[str]:
    """Split normalised text into alphanumeric tokens (numbers preserved)."""
    return _TOKEN_RE.findall(normalize_text(text))


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Drop stopwords; keeps tokens with digits (e.g. ``75``, ``10pm``)."""
    return [token for token in tokens if token not in STOPWORDS]


# ---------------------------------------------------------------------------
# Light stemming
# ---------------------------------------------------------------------------


def stem(token: str) -> str:
    """Return a conservative stem for one lowercase token.

    Examples: ``timings -> timing``, ``closing -> clos``, ``books -> book``,
    ``libraries -> library``. Numbers and short tokens are returned unchanged.
    """
    if not token or len(token) <= 3 or token.isdigit():
        return token

    word = token

    # Plurals.
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]

    # Verb / adverb endings, only when a reasonable stem remains.
    if len(word) > _MIN_STEM_LENGTH:
        for suffix in ("ingly", "edly", "ing", "ed", "ly"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                break

    # Trailing silent "e" so that "close"/"closes"/"closed" agree.
    if len(word) > _MIN_STEM_LENGTH and word.endswith("e"):
        word = word[:-1]

    return word


def stem_tokens(tokens: list[str]) -> list[str]:
    """Stem a token list, preserving order."""
    return [stem(token) for token in tokens]


# ---------------------------------------------------------------------------
# Processed text container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProcessedText:
    """Result of the preprocessing pipeline for one piece of text."""

    raw: str
    normalized: str
    tokens: tuple[str, ...]
    content_tokens: tuple[str, ...]
    stems: tuple[str, ...]

    @property
    def keyword_terms(self) -> tuple[str, ...]:
        """Unique stems in first-appearance order (used for overlap scoring)."""
        seen: set[str] = set()
        ordered: list[str] = []
        for value in self.stems:
            if value and value not in seen:
                seen.add(value)
                ordered.append(value)
        return tuple(ordered)

    def original_for(self, stem_value: str) -> str:
        """Return the first original token that produced ``stem_value``."""
        for token, stem_value_candidate in zip(self.content_tokens, self.stems):
            if stem_value_candidate == stem_value:
                return token
        return stem_value

    def display_terms(self) -> list[str]:
        """Unique original tokens corresponding to :attr:`keyword_terms`."""
        return [self.original_for(term) for term in self.keyword_terms]

    @property
    def is_empty(self) -> bool:
        return not self.keyword_terms


def preprocess_text(text: str) -> ProcessedText:
    """Run the full preprocessing pipeline on arbitrary text."""
    normalized = normalize_text(text)
    tokens = _TOKEN_RE.findall(normalized)
    content_tokens = remove_stopwords(tokens)
    stems = stem_tokens(content_tokens)
    return ProcessedText(
        raw=str(text),
        normalized=normalized,
        tokens=tuple(tokens),
        content_tokens=tuple(content_tokens),
        stems=tuple(stems),
    )


def preprocess_many(texts: list[str]) -> list[ProcessedText]:
    """Convenience wrapper for batch preprocessing."""
    return [preprocess_text(text) for text in texts]


# ---------------------------------------------------------------------------
# Helpers for indexed documents
# ---------------------------------------------------------------------------


def stems_from_phrase(text: str) -> list[str]:
    """Return ordered stems for a keyword/paraphrase phrase, stopwords removed."""
    return stem_tokens(remove_stopwords(tokenize(text)))


def unique_stems(text: str) -> set[str]:
    """Set of unique stems present in a phrase (convenient for index building)."""
    return set(stems_from_phrase(text))
