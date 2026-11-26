"""Semantic retrieval with sentence embeddings (algorithm C).

Model
-----
``sentence-transformers/all-MiniLM-L6-v2`` (384-dimensional, ~90 MB). It maps a
question to a dense vector so that *meaning* rather than shared words decides the
match: "When does the library shut?" can retrieve "library closing hours" even
though the two share only one word.

Design notes
------------
* **Lazy loading.** Importing this module never imports torch or downloads
  weights. The model is loaded on the first :meth:`SemanticRetriever.search`
  (or explicit :meth:`build_index`), so the app, the admin pages and the test
  suite all keep working on a machine where the heavy dependencies are absent.
* **Persistent embedding cache.** FAQ vectors are written to
  ``vector_db/faq_embeddings.npy`` with a JSON sidecar recording the model name,
  record count, dimension and a content fingerprint. The cache is reused only
  when the fingerprint matches, so editing ``faqs.json`` or switching models
  triggers a rebuild instead of silently serving stale vectors.
* **Graceful degradation.** A missing package or unavailable model does not
  crash the app: :meth:`search` returns an empty result whose
  ``details["reason"]`` is ``"model_unavailable"`` and whose ``details["error"]``
  explains what to install. Call :meth:`build_index` directly to get the
  exception instead.

Scoring
-------
``score = cosine(embed(query), embed(faq_question_and_paraphrases))`` in
``[0, 1]``. Cosine similarity from a sentence encoder is **not** a calibrated
probability - a score of 0.62 does not mean 62% likely correct. Thresholds are
tuned empirically in Phase 9.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from core.preprocessing import preprocess_text
from core.retrieval_result import RetrievalMatch, RetrievalResult, match_from_faq
from utils.config import settings
from utils.helpers import utc_timestamp
from utils.logger import get_logger

log = get_logger(__name__)

ALGORITHM_NAME = "semantic"

EMBEDDINGS_FILENAME = "faq_embeddings.npy"
EMBEDDINGS_META_FILENAME = "faq_embeddings_meta.json"

#: Loaded models, keyed by model name, reused across retriever instances.
_MODEL_CACHE: dict[str, Any] = {}


class SemanticModelError(RuntimeError):
    """Raised when the embedding model cannot be imported or loaded."""


# ---------------------------------------------------------------------------
# Model handling (all imports are lazy)
# ---------------------------------------------------------------------------


def is_model_available() -> bool:
    """Whether ``sentence_transformers`` can be imported right now."""
    try:
        import sentence_transformers  # noqa: F401
    except Exception:  # ImportError, OSError from broken torch, etc.
        return False
    return True


def parse_model_error(exc: Exception) -> str:
    """Turn a loading failure into an actionable message."""
    text = str(exc)
    if "No such file or directory" in text or "Connection" in text or "resolve" in text:
        return (
            "The embedding model could not be downloaded. The first run needs "
            "internet access to fetch all-MiniLM-L6-v2 (~90 MB from Hugging Face)."
        )
    return f"Embedding model failed to load: {text}"


def load_model(model_name: str | None = None):
    """Load (and memoise) the SentenceTransformer model.

    Raises
    ------
    SemanticModelError
        If ``sentence-transformers`` is not installed or the model cannot be
        downloaded/constructed.
    """
    name = model_name or settings.embedding_model_name
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name]

    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # pragma: no cover - exercised only without deps
        raise SemanticModelError(
            "sentence-transformers is not installed. Run: "
            "pip install -r requirements.txt (this installs torch as well)."
        ) from exc

    cache_dir = settings.vector_db_dir / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        model = SentenceTransformer(name, cache_folder=str(cache_dir))
    except Exception as exc:  # download or architecture failure
        raise SemanticModelError(parse_model_error(exc)) from exc

    _MODEL_CACHE[name] = model
    log.info("Loaded embedding model %s", name)
    return model


def clear_model_cache() -> None:
    """Drop loaded models (tests / low-memory situations)."""
    _MODEL_CACHE.clear()


# ---------------------------------------------------------------------------
# Corpus text + cache fingerprint
# ---------------------------------------------------------------------------


def faq_document_text(faq: Mapping) -> str:
    """Text embedded for one FAQ: its question plus paraphrases.

    Natural sentences are used because sentence encoders are trained on them;
    keyword fragments such as "bus, pass" would produce noisier vectors.
    """
    question = str(faq.get("question", "")).strip()
    paraphrases = [str(item).strip() for item in faq.get("paraphrases", []) if str(item).strip()]
    if paraphrases:
        return " ".join([question, *paraphrases])
    return question


def faqs_fingerprint(faqs: Sequence[Mapping], model_name: str) -> str:
    """Stable hash of the model name and the FAQ text that gets embedded."""
    digest = hashlib.sha256()
    digest.update(model_name.encode("utf-8"))
    for faq in faqs:
        digest.update(str(faq.get("id", "")).encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(faq_document_text(faq).encode("utf-8"))
        digest.update(b"\x1e")
    return digest.hexdigest()


def cache_paths(vector_db_dir: str | Path | None = None) -> tuple[Path, Path]:
    """Return ``(embeddings_path, meta_path)`` inside the vector DB directory."""
    directory = Path(vector_db_dir) if vector_db_dir else settings.vector_db_dir
    return directory / EMBEDDINGS_FILENAME, directory / EMBEDDINGS_META_FILENAME


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------


class SemanticRetriever:
    """Sentence-embedding index over the FAQ corpus."""

    def __init__(
        self,
        faqs: Sequence[Mapping],
        *,
        top_k: int | None = None,
        threshold: float | None = None,
        model_name: str | None = None,
        vector_db_dir: str | Path | None = None,
        use_cache: bool = True,
    ) -> None:
        self.top_k = top_k or settings.top_k
        self.threshold = (
            settings.semantic_threshold if threshold is None else float(threshold)
        )
        self.model_name = model_name or settings.embedding_model_name
        self.use_cache = use_cache
        self.embeddings_path, self.meta_path = cache_paths(vector_db_dir)

        self._faqs: list[dict] = []
        self._faq_stems: list[frozenset[str]] = []
        self._embeddings: np.ndarray | None = None
        self._load_error: str | None = None
        self._loaded_from_cache = False
        self.refresh(faqs)

    # -- Index management ---------------------------------------------------
    def refresh(self, faqs: Sequence[Mapping]) -> "SemanticRetriever":
        """Replace the corpus; embeddings are rebuilt lazily on next use."""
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
        self._embeddings = None
        self._loaded_from_cache = False
        self._load_error = None
        return self

    @property
    def size(self) -> int:
        return len(self._faqs)

    @property
    def dimension(self) -> int:
        return int(self._embeddings.shape[1]) if self._embeddings is not None else 0

    @property
    def is_ready(self) -> bool:
        return self._embeddings is not None

    @property
    def cache_dir(self) -> Path:
        return self.embeddings_path.parent

    @property
    def load_error(self) -> str | None:
        return self._load_error

    # -- Embedding ----------------------------------------------------------
    def _read_cache(self) -> np.ndarray | None:
        if not self.use_cache:
            return None
        if not self.embeddings_path.exists() or not self.meta_path.exists():
            return None
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("Ignoring unreadable embedding cache metadata")
            return None

        expected = {
            "model_name": self.model_name,
            "count": self.size,
            "fingerprint": faqs_fingerprint(self._faqs, self.model_name),
        }
        mismatched = {
            key: (meta.get(key), value)
            for key, value in expected.items()
            if meta.get(key) != value
        }
        if mismatched:
            log.info("Embedding cache stale (%s); rebuilding", ", ".join(mismatched))
            return None

        try:
            matrix = np.load(self.embeddings_path)
        except (OSError, ValueError) as exc:
            log.warning("Could not read cached embeddings: %s", exc)
            return None

        if matrix.ndim != 2 or matrix.shape[0] != self.size:
            log.warning("Cached embedding matrix has unexpected shape %s", matrix.shape)
            return None
        return matrix.astype(np.float32, copy=False)

    def _write_cache(self, matrix: np.ndarray) -> None:
        if not self.use_cache:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(self.embeddings_path, matrix)
            meta = {
                "model_name": self.model_name,
                "count": int(matrix.shape[0]),
                "dimension": int(matrix.shape[1]),
                "fingerprint": faqs_fingerprint(self._faqs, self.model_name),
                "created_at": utc_timestamp(),
            }
            self.meta_path.write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
            log.info("Saved %d FAQ embeddings to %s", matrix.shape[0], self.embeddings_path)
        except OSError as exc:
            log.warning("Could not persist embeddings: %s", exc)

    def _embed(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        model = load_model(self.model_name)
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim == 1:  # single text edge case
            matrix = matrix.reshape(1, -1)
        return matrix

    def build_index(self, *, force: bool = False) -> "SemanticRetriever":
        """Embed the FAQ corpus (from cache when valid).

        Raises
        ------
        SemanticModelError
            If the model cannot be loaded. :meth:`search` catches this instead.
        """
        if self._embeddings is not None and not force:
            return self
        if not self._faqs:
            raise SemanticModelError("Cannot embed an empty FAQ dataset.")

        if not force:
            cached = self._read_cache()
            if cached is not None:
                self._embeddings = cached
                self._loaded_from_cache = True
                log.info("Loaded %d FAQ embeddings from cache", cached.shape[0])
                return self

        started = time.perf_counter()
        matrix = self._embed([faq_document_text(faq) for faq in self._faqs])
        if matrix.shape[0] != self.size:
            raise SemanticModelError(
                f"Embedding count mismatch: {matrix.shape[0]} vectors for {self.size} FAQs."
            )
        self._embeddings = matrix
        self._loaded_from_cache = False
        self._write_cache(matrix)
        log.info(
            "Embedded %d FAQs in %.0f ms (dim=%d)",
            matrix.shape[0],
            (time.perf_counter() - started) * 1000,
            matrix.shape[1],
        )
        return self

    # -- Search -------------------------------------------------------------
    def search(self, query: str, *, top_k: int | None = None) -> RetrievalResult:
        """Return the top-k FAQs by embedding cosine similarity."""
        start = time.perf_counter()
        k = top_k or self.top_k
        text = str(query or "")

        processed = preprocess_text(text)
        if processed.is_empty:
            return self._result(text, [], start, {"reason": "empty_query"},
                                query_terms=list(processed.display_terms()))

        try:
            self.build_index()
        except SemanticModelError as exc:
            self._load_error = str(exc)
            log.error("Semantic retrieval unavailable: %s", exc)
            return self._result(
                text,
                [],
                start,
                {"reason": "model_unavailable", "error": str(exc)},
                query_terms=list(processed.display_terms()),
            )

        assert self._embeddings is not None
        query_vector = self._embed([text])[0]
        norms = np.linalg.norm(self._embeddings, axis=1) * float(
            np.linalg.norm(query_vector)
        )
        norms[norms == 0] = 1.0
        similarities = (self._embeddings @ query_vector) / norms

        matches: list[RetrievalMatch] = []
        order = np.argsort(-similarities, kind="stable")
        candidates = [int(i) for i in order if similarities[i] > 0][:k]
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

        return self._result(
            text,
            matches,
            start,
            {
                "query_terms": list(processed.display_terms()),
                "model_name": self.model_name,
                "dimension": self.dimension,
                "index_documents": self.size,
                "loaded_from_cache": self._loaded_from_cache,
            },
        )

    def _result(
        self,
        query: str,
        matches: list[RetrievalMatch],
        started: float,
        details: dict[str, Any],
        *,
        query_terms: list[str] | None = None,
    ) -> RetrievalResult:
        elapsed_ms = (time.perf_counter() - started) * 1000
        if query_terms is not None:
            details.setdefault("query_terms", query_terms)
        result = RetrievalResult(
            query=query,
            algorithm=ALGORITHM_NAME,
            matches=matches,
            retrieval_time_ms=round(elapsed_ms, 3),
            threshold=self.threshold,
            details=details,
        )
        log.debug(
            "semantic | %r -> %s (%.3f) in %.3f ms",
            result.query,
            result.best.faq_id if result.best else None,
            result.best_score,
            result.retrieval_time_ms,
        )
        return result

    def _shared_terms(self, processed, index: int) -> list[str]:
        """Words the query and FAQ happen to share.

        Explanatory only: the encoder ranks by meaning, not by these overlaps.
        """
        stems = self._faq_stems[index]
        return [
            processed.original_for(term)
            for term in processed.keyword_terms
            if term in stems
        ]


def semantic_search(
    query: str,
    faqs: Sequence[Mapping],
    *,
    top_k: int | None = None,
    threshold: float | None = None,
) -> RetrievalResult:
    """One-shot helper that builds an index and searches (handy in tests)."""
    return SemanticRetriever(faqs, top_k=top_k, threshold=threshold).search(query)
