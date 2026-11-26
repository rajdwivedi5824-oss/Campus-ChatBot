"""Chatbot engine: one façade over the three retrievers.

Responsibilities
----------------
* own a keyword, a TF-IDF and a semantic retriever over the same FAQ dataset;
* answer with a single explicit algorithm, or with ``"auto"``;
* apply each algorithm's own threshold from the settings;
* return the standard fallback answer when no algorithm is confident;
* log every answered question to ``data/conversations.csv`` and every
  unanswered one to ``data/unanswered_questions.csv``;
* record response time (wall clock of the whole request) and retrieval time.

Auto mode
---------
Order: **semantic -> TF-IDF -> keyword**. The first algorithm whose best score
clears its threshold wins. This is a confidence cascade, not a vote: the
semantic model is tried first because it measured best in Phase 5, and the
lexical retrievers remain as a safety net if the model is unavailable or the
phrasing is unusual.

Thresholds are per-algorithm (keyword 0.35, TF-IDF 0.25, semantic 0.45 by
default) because their scores live on different scales. Scores are similarities,
never calibrated probabilities.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from core.faq_store import load_faqs
from core.retrieval_result import RetrievalResult
from utils.config import FALLBACK_ANSWER, settings
from utils.helpers import generate_query_id, utc_timestamp
from utils.logger import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from algorithms.keyword_matching import KeywordMatcher
    from algorithms.semantic_search import SemanticRetriever
    from algorithms.tfidf_retrieval import TfidfRetriever

log = get_logger(__name__)

ALGORITHMS: tuple[str, ...] = ("keyword", "tfidf", "semantic")
AUTO_MODE = "auto"
AUTO_ORDER: tuple[str, ...] = ("semantic", "tfidf", "keyword")

ALGORITHM_LABELS: dict[str, str] = {
    "keyword": "Keyword Matching",
    "tfidf": "TF-IDF Cosine",
    "semantic": "Semantic (MiniLM)",
    "auto": "Auto (Semantic → TF-IDF → Keyword)",
}

CONVERSATION_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "query_id",
    "query",
    "requested_algorithm",
    "resolved_algorithm",
    "faq_id",
    "matched_question",
    "category",
    "score",
    "is_confident",
    "is_fallback",
    "response_time_ms",
    "retrieval_time_ms",
    "attempts_summary",
)

UNANSWERED_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "query_id",
    "query",
    "requested_algorithm",
    "best_algorithm",
    "best_faq_id",
    "best_question",
    "best_score",
    "attempts_summary",
)

_CSV_LOCK = threading.Lock()


def _safe_timestamp_slug() -> str:
    return utc_timestamp().replace(":", "").replace("-", "").replace("T", "_").replace("Z", "")


def _attempts_summary(attempts: Sequence[Mapping[str, Any]]) -> str:
    """Compact one-line trace of the cascade, e.g. ``semantic:0.412|tfidf*:0.318``.

    A trailing ``*`` marks the attempt that was accepted as confident.
    """
    parts: list[str] = []
    for attempt in attempts:
        marker = "*" if attempt.get("is_confident") else ""
        parts.append(f"{attempt['algorithm']}{marker}:{attempt['score']:.3f}")
    return "|".join(parts)


@dataclass
class ChatAnswer:
    """Everything one question produced, including the fallback decision."""

    query: str
    answer: str
    requested_algorithm: str
    resolved_algorithm: str | None
    match: "Any | None"
    attempts: list[dict[str, Any]] = field(default_factory=list)
    is_fallback: bool = False
    is_confident: bool = False
    response_time_ms: float = 0.0
    retrieval_time_ms: float = 0.0
    timestamp: str = ""
    query_id: str = ""
    semantic_unavailable: bool = False

    # -- Convenience -------------------------------------------------------
    @property
    def faq_id(self) -> str | None:
        return self.match.faq_id if self.match else None

    @property
    def category(self) -> str | None:
        return self.match.category if self.match else None

    @property
    def score(self) -> float:
        return float(self.match.score) if self.match else 0.0

    @property
    def matched_question(self) -> str | None:
        return self.match.question if self.match else None

    @property
    def matched_terms(self) -> list[str]:
        return list(self.match.matched_terms) if self.match else []

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "requested_algorithm": self.requested_algorithm,
            "resolved_algorithm": self.resolved_algorithm,
            "match": self.match.to_dict() if self.match else None,
            "attempts": list(self.attempts),
            "is_fallback": self.is_fallback,
            "is_confident": self.is_confident,
            "response_time_ms": self.response_time_ms,
            "retrieval_time_ms": self.retrieval_time_ms,
            "timestamp": self.timestamp,
            "query_id": self.query_id,
            "semantic_unavailable": self.semantic_unavailable,
        }


class ChatbotEngine:
    """Orchestrates retrieval, confidence handling and conversation logging."""

    def __init__(
        self,
        faqs: Sequence[Mapping] | None = None,
        *,
        default_algorithm: str | None = None,
        top_k: int | None = None,
        thresholds: Mapping[str, float] | None = None,
        log_conversations: bool = True,
        conversation_path: str | Path | None = None,
        unanswered_path: str | Path | None = None,
        use_semantic_cache: bool = True,
    ) -> None:
        self.faqs: list[dict] = list(faqs) if faqs is not None else load_faqs()
        self.top_k = top_k or settings.top_k
        self.default_algorithm = default_algorithm or settings.default_algorithm
        if self.default_algorithm not in (*ALGORITHMS, AUTO_MODE):
            raise ValueError(
                f"Unknown default algorithm {self.default_algorithm!r}; "
                f"expected one of {(*ALGORITHMS, AUTO_MODE)}"
            )

        self.thresholds: dict[str, float] = {
            name: (
                float(thresholds[name])
                if thresholds and name in thresholds
                else settings.threshold_for(name)
            )
            for name in ALGORITHMS
        }

        self.log_conversations = log_conversations
        self.conversation_path = Path(conversation_path or settings.conversations_path)
        self.unanswered_path = Path(unanswered_path or settings.unanswered_path)
        self.use_semantic_cache = use_semantic_cache

        self._retrievers: dict[str, Any] = {}
        self._semantic_disabled = False
        log.info(
            "Engine ready: %d FAQs, default=%s, thresholds=%s",
            len(self.faqs),
            self.default_algorithm,
            self.thresholds,
        )

    # -- Retriever management ----------------------------------------------
    @property
    def faq_count(self) -> int:
        return len(self.faqs)

    def get_retriever(self, algorithm: str):
        """Return (and lazily build) the retriever for one algorithm."""
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm {algorithm!r}; expected one of {ALGORITHMS}")
        if algorithm in self._retrievers:
            return self._retrievers[algorithm]

        if algorithm == "keyword":
            from algorithms.keyword_matching import KeywordMatcher

            retriever: Any = KeywordMatcher(
                self.faqs, top_k=self.top_k, threshold=self.thresholds["keyword"]
            )
        elif algorithm == "tfidf":
            from algorithms.tfidf_retrieval import TfidfRetriever

            retriever = TfidfRetriever(
                self.faqs, top_k=self.top_k, threshold=self.thresholds["tfidf"]
            )
        else:
            from algorithms.semantic_search import SemanticRetriever

            retriever = SemanticRetriever(
                self.faqs,
                top_k=self.top_k,
                threshold=self.thresholds["semantic"],
                use_cache=self.use_semantic_cache,
            )
        self._retrievers[algorithm] = retriever
        return retriever

    def refresh_faqs(self, faqs: Sequence[Mapping]) -> None:
        """Replace the FAQ corpus and drop every built index."""
        self.faqs = [dict(faq) for faq in faqs]
        self._retrievers.clear()
        self._semantic_disabled = False
        log.info("Engine FAQ corpus refreshed: %d records", len(self.faqs))

    # -- Retrieval ---------------------------------------------------------
    def retrieve(self, query: str, algorithm: str) -> RetrievalResult:
        """Run a single algorithm without logging (used by the compare page)."""
        if algorithm == AUTO_MODE:
            raise ValueError("retrieve() needs one concrete algorithm")
        return self.get_retriever(algorithm).search(query)

    def ask(self, query: str, algorithm: str | None = None) -> ChatAnswer:
        """Answer one question, applying thresholds and the fallback policy."""
        import time

        started = time.perf_counter()
        requested = algorithm or self.default_algorithm
        if requested not in (*ALGORITHMS, AUTO_MODE):
            raise ValueError(
                f"Unknown algorithm {requested!r}; expected one of {(*ALGORITHMS, AUTO_MODE)}"
            )

        text = str(query or "").strip()
        query_id = generate_query_id()
        timestamp = utc_timestamp()

        attempts: list[dict[str, Any]] = []
        chosen: RetrievalResult | None = None
        semantic_unavailable = False

        if text:
            order = AUTO_ORDER if requested == AUTO_MODE else (requested,)
            for name in order:
                if name == "semantic" and self._semantic_disabled:
                    attempts.append(
                        {
                            "algorithm": name,
                            "score": 0.0,
                            "faq_id": None,
                            "is_confident": False,
                            "reason": "model_unavailable",
                        }
                    )
                    semantic_unavailable = True
                    continue

                result = self.get_retriever(name).search(text)
                reason = result.details.get("reason")
                if reason == "model_unavailable":
                    self._semantic_disabled = True
                    semantic_unavailable = True
                    log.warning("Semantic retriever disabled for this session: %s",
                                result.details.get("error"))

                attempts.append(
                    {
                        "algorithm": name,
                        "score": round(result.best_score, 6),
                        "faq_id": result.best.faq_id if result.best else None,
                        "is_confident": result.is_confident,
                        "threshold": result.threshold,
                        "reason": reason,
                    }
                )
                if result.is_confident:
                    chosen = result
                    break

        is_fallback = chosen is None
        match = chosen.best if chosen else None

        if is_fallback:
            answer_text = FALLBACK_ANSWER
            resolved = None
        else:
            assert chosen is not None and chosen.best is not None
            answer_text = chosen.best.answer
            resolved = chosen.algorithm

        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        answer = ChatAnswer(
            query=text,
            answer=answer_text,
            requested_algorithm=requested,
            resolved_algorithm=resolved,
            match=match if not is_fallback else None,
            attempts=attempts,
            is_fallback=is_fallback,
            is_confident=not is_fallback,
            response_time_ms=elapsed_ms,
            retrieval_time_ms=(
                round(chosen.retrieval_time_ms, 3) if chosen else 0.0
            ),
            timestamp=timestamp,
            query_id=query_id,
            semantic_unavailable=semantic_unavailable,
        )

        if self.log_conversations:
            self._log(answer)
        return answer

    # -- Logging -----------------------------------------------------------
    def _log(self, answer: ChatAnswer) -> None:
        summary = _attempts_summary(answer.attempts)
        try:
            if answer.is_fallback:
                best = max(
                    (attempt for attempt in answer.attempts if attempt.get("faq_id")),
                    key=lambda attempt: attempt["score"],
                    default=None,
                )
                self._append_row(
                    self.unanswered_path,
                    UNANSWERED_COLUMNS,
                    {
                        "timestamp": answer.timestamp,
                        "query_id": answer.query_id,
                        "query": answer.query,
                        "requested_algorithm": answer.requested_algorithm,
                        "best_algorithm": best["algorithm"] if best else "",
                        "best_faq_id": best["faq_id"] if best else "",
                        "best_question": self._question_for(best["faq_id"]) if best else "",
                        "best_score": f"{best['score']:.6f}" if best else "0.000000",
                        "attempts_summary": summary,
                    },
                )
            else:
                self._append_row(
                    self.conversation_path,
                    CONVERSATION_COLUMNS,
                    {
                        "timestamp": answer.timestamp,
                        "query_id": answer.query_id,
                        "query": answer.query,
                        "requested_algorithm": answer.requested_algorithm,
                        "resolved_algorithm": answer.resolved_algorithm or "",
                        "faq_id": answer.faq_id or "",
                        "matched_question": (answer.matched_question or "").replace("\n", " "),
                        "category": answer.category or "",
                        "score": f"{answer.score:.6f}",
                        "is_confident": answer.is_confident,
                        "is_fallback": answer.is_fallback,
                        "response_time_ms": f"{answer.response_time_ms:.3f}",
                        "retrieval_time_ms": f"{answer.retrieval_time_ms:.3f}",
                        "attempts_summary": summary,
                    },
                )
        except OSError as exc:  # never let logging break a reply
            log.error("Could not write conversation log: %s", exc)

    def _question_for(self, faq_id: str) -> str:
        for faq in self.faqs:
            if faq.get("id") == faq_id:
                return str(faq.get("question", "")).replace("\n", " ")
        return ""

    @staticmethod
    def _append_row(path: Path, columns: Sequence[str], row: Mapping[str, Any]) -> None:
        """Append one row, writing the header first and rotating on schema drift."""
        import csv

        with _CSV_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            needs_header = not path.exists() or path.stat().st_size == 0

            if not needs_header:
                with path.open("r", encoding="utf-8", newline="") as handle:
                    existing_header = next(csv.reader(handle), [])
                if tuple(existing_header) != tuple(columns):
                    backup = path.with_name(
                        f"{path.stem}_backup_{_safe_timestamp_slug()}{path.suffix}"
                    )
                    path.replace(backup)
                    log.warning(
                        "Existing log %s had an outdated schema; moved to %s",
                        path,
                        backup,
                    )
                    needs_header = True

            with path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(columns))
                if needs_header:
                    writer.writeheader()
                writer.writerow({key: row.get(key, "") for key in columns})


def create_engine(**kwargs: Any) -> ChatbotEngine:
    """Small factory used by the Streamlit pages (cached there)."""
    return ChatbotEngine(**kwargs)
