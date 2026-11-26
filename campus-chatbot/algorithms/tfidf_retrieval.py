"""TF-IDF cosine-similarity retrieval (algorithm B).

Each FAQ becomes one searchable document:

    question + keywords (twice) + paraphrases

Repeating the curated keyword block gives those terms extra weight without
leaving the TF-IDF framework. The answer text is **not** indexed: answers are
long and would let incidental wording outrank the actual question match.

The vectoriser is configured from :mod:`utils.config` settings so the whole
pipeline can be tuned from ``.env``:

    ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
    min_df=settings.tfidf_min_df, max_features=settings.tfidf_max_features

Scoring
-------
``score = cosine(tfidf(query), tfidf(faq_document))`` in ``[0, 1]``.
Cosine similarity is a lexical similarity measure, **not** a calibrated
probability: 0.62 does not mean "62% likely to be correct".

Compared with keyword overlap, TF-IDF adds term rarity (IDF) and bigrams, so
"library hours" and "fee payment deadline" are weighted by how distinctive they
are across the FAQ corpus instead of counting every overlap equally.
"""

from __future__ import annotations

import time
from typing import Mapping, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from core.preprocessing import preprocess_text
from core.retrieval_result import RetrievalMatch, RetrievalResult, match_from_faq
from utils.config import settings
from utils.logger import get_logger

log = get_logger(__name__)

ALGORITHM_NAME = "tfidf"

_KEYWORD_REPEATS = 2


def build_document(faq: Mapping) -> str:
    """Build the indexed text for one FAQ record."""
    question = str(faq.get("question", ""))
    keywords = " ".join(str(keyword) for keyword in faq.get("keywords", []))
    paraphrases = " ".join(str(item) for item in faq.get("paraphrases", []))
    keyword_block = " ".join([keywords] * _KEYWORD_REPEATS).strip()
    return " ".join(part for part in (question, keyword_block, paraphrases) if part)


class TfidfRetriever:
    """TF-IDF index over the FAQ corpus with cosine-similarity search."""

    def __init__(
        self,
        faqs: Sequence[Mapping],
        *,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> None:
        self.top_k = top_k or settings.top_k
        self.threshold = (
            settings.tfidf_threshold if threshold is None else float(threshold)
        )
        self._faqs: list[dict] = []
        self._faq_stems: list[frozenset[str]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self.refresh(faqs)

    # -- Configuration ------------------------------------------------------
    def _build_vectorizer(self) -> TfidfVectorizer:
        """Create a vectoriser from the project settings."""
        return TfidfVectorizer(
            lowercase=True,
            ngram_range=settings.tfidf_ngram_range,
            sublinear_tf=settings.tfidf_sublinear_tf,
            min_df=settings.tfidf_min_df,
            max_features=settings.tfidf_max_features,
            stop_words=settings.tfidf_stop_words,
        )

    # -- Index management ---------------------------------------------------
    def refresh(self, faqs: Sequence[Mapping]) -> "TfidfRetriever":
        """Fit a fresh vectoriser and matrix over ``faqs``."""
        self._faqs = [dict(faq) for faq in faqs]
        self._faq_stems = [
            frozenset(
                preprocess_text(
                    " ".join(
                        [
                            str(faq.get("question", "")),
                            *[str(k) for k in faq.get("keywords", [])],
                            *[str(p) for p in faq.get("paraphrases", [])],
                        ]
                    )
                ).keyword_terms
            )
            for faq in self._faqs
        ]

        documents = [build_document(faq) for faq in self._faqs]
        if not documents:
            self._vectorizer = None
            self._matrix = None
            log.warning("TF-IDF index requested with an empty FAQ list")
            return self

        try:
            vectorizer = self._build_vectorizer()
            matrix = vectorizer.fit_transform(documents)
        except ValueError as exc:  # empty vocabulary (e.g. all-stopword docs)
            log.warning("TF-IDF index could not be built: %s", exc)
            self._vectorizer = None
            self._matrix = None
            return self

        self._vectorizer = vectorizer
        self._matrix = matrix
        log.debug(
            "TF-IDF index built: %d documents, %d features",
            matrix.shape[0],
            matrix.shape[1],
        )
        return self

    @property
    def size(self) -> int:
        """Number of indexed FAQ documents."""
        return len(self._faqs)

    @property
    def vocabulary_size(self) -> int:
        """Number of TF-IDF features (unigrams + bigrams) in the vocabulary."""
        if self._vectorizer is None:
            return 0
        return len(self._vectorizer.vocabulary_)

    @property
    def is_ready(self) -> bool:
        return self._matrix is not None and self._vectorizer is not None

    # -- Search -------------------------------------------------------------
    def search(self, query: str, *, top_k: int | None = None) -> RetrievalResult:
        """Return the top-k FAQs by cosine similarity to ``query``."""
        start = time.perf_counter()
        k = top_k or self.top_k
        text = str(query or "")

        processed = preprocess_text(text)
        if processed.is_empty or not self.is_ready:
            elapsed_ms = (time.perf_counter() - start) * 1000
            reason = "empty_query" if processed.is_empty else "empty_index"
            return RetrievalResult(
                query=text,
                algorithm=ALGORITHM_NAME,
                matches=[],
                retrieval_time_ms=round(elapsed_ms, 3),
                threshold=self.threshold,
                details={"reason": reason},
            )

        assert self._vectorizer is not None and self._matrix is not None
        query_vector = self._vectorizer.transform([text])
        similarities = np.asarray(linear_kernel(query_vector, self._matrix)).ravel()

        matches: list[RetrievalMatch] = []
        if similarities.size:
            # Only positive similarities are candidates; ties break by FAQ id.
            candidates = [
                index
                for index in np.argsort(-similarities, kind="stable")
                if similarities[index] > 0
            ][:k]
            candidates.sort(key=lambda i: (-float(similarities[i]), self._faqs[i]["id"]))
            for rank, index in enumerate(candidates, start=1):
                matches.append(
                    match_from_faq(
                        rank,
                        self._faqs[index],
                        round(float(similarities[index]), 6),
                        matched_terms=self._shared_terms(processed, index),
                    )
                )

        elapsed_ms = (time.perf_counter() - start) * 1000
        result = RetrievalResult(
            query=text,
            algorithm=ALGORITHM_NAME,
            matches=matches,
            retrieval_time_ms=round(elapsed_ms, 3),
            threshold=self.threshold,
            details={
                "query_terms": list(processed.display_terms()),
                "index_documents": self.size,
                "vocabulary_size": self.vocabulary_size,
                "query_nonzero_features": int(query_vector.nnz),
            },
        )
        log.debug(
            "tfidf | %r -> %s (%.3f) in %.3f ms",
            result.query,
            result.best.faq_id if result.best else None,
            result.best_score,
            result.retrieval_time_ms,
        )
        return result

    def _shared_terms(self, processed, index: int) -> list[str]:
        """Explain a match: query words whose stems occur in the FAQ text.

        Purely explanatory - the ranking itself comes from cosine similarity.
        """
        stems = self._faq_stems[index]
        return [
            original
            for term in processed.keyword_terms
            if term in stems
            for original in [processed.original_for(term)]
        ]

    def similarity_breakdown(self, query: str, faq_id: str) -> dict[str, float]:
        """Return per-term cosine contributions for one query/FAQ pair.

        Useful for the comparison page's "why did this rank here?" panel.
        """
        if not self.is_ready:
            return {}
        assert self._vectorizer is not None and self._matrix is not None
        index = next(
            (i for i, faq in enumerate(self._faqs) if faq.get("id") == faq_id), None
        )
        if index is None:
            return {}

        query_vector = self._vectorizer.transform([str(query or "")])
        faq_vector = self._matrix.getrow(index)
        product = query_vector.multiply(faq_vector).tocsr()
        feature_names = self._vectorizer.get_feature_names_out()
        terms = {
            str(feature_names[col]): float(product[0, col])
            for col in product.indices
        }
        return dict(sorted(terms.items(), key=lambda item: -item[1]))


def tfidf_search(
    query: str,
    faqs: Sequence[Mapping],
    *,
    top_k: int | None = None,
    threshold: float | None = None,
) -> RetrievalResult:
    """One-shot helper that fits an index and searches (handy in tests)."""
    return TfidfRetriever(faqs, top_k=top_k, threshold=threshold).search(query)
