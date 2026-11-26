"""Central configuration for the Campus Service Chatbot.

Every other module imports settings from here. Paths are resolved relative to
the project root (the folder that contains ``app.py``), so the project works on
Windows, macOS and Linux without hardcoded absolute paths.

Usage
-----
>>> from utils.config import settings, ensure_directories
>>> ensure_directories()
>>> settings.faq_path
PosixPath('/.../campus-chatbot/data/faqs.json')
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

#: .../campus-chatbot  (utils/config.py -> utils -> project root)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
VECTOR_DB_DIR: Path = PROJECT_ROOT / "vector_db"
LOG_DIR: Path = PROJECT_ROOT / "logs"


def _load_dotenv() -> None:
    """Load ``.env`` if python-dotenv is installed.

    Loading is optional so that config can be imported before dependencies are
    installed (useful during tests and first-run diagnostics).
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - only before pip install
        return

    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        # Do not override variables already set in the real environment.
        load_dotenv(env_file, override=False)


_load_dotenv()


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# Domain constants
# ---------------------------------------------------------------------------

#: The ten campus service categories used by the FAQ dataset (Phase 2).
CATEGORIES: tuple[str, ...] = (
    "Hostel Complaints",
    "Library Timings",
    "Fee Payments",
    "Student ID Cards",
    "Transportation",
    "Examination",
    "Attendance",
    "Scholarships",
    "Academic Information",
    "Administrative Services",
)

#: Retrieval algorithm identifiers used across the app and the logs.
ALGORITHMS: tuple[str, ...] = ("keyword", "tfidf", "semantic")

#: Human readable names for UI labels.
ALGORITHM_LABELS: dict[str, str] = {
    "keyword": "Keyword Matching",
    "tfidf": "TF-IDF Cosine Similarity",
    "semantic": "Semantic Embeddings",
    "auto": "Automatic (best result)",
}

#: Message returned when no FAQ clears the confidence threshold.
FALLBACK_ANSWER: str = (
    "I'm unable to find a reliable answer to your question. Please contact the "
    "relevant university department or try rephrasing your question."
)

# ---------------------------------------------------------------------------
# Theme (navy blue / white professional dashboard)
# ---------------------------------------------------------------------------

# Dark "liquid glass" palette: translucent surfaces over a near-black
# background lit by neon magenta, electric pink and violet ambient light. The
# legacy constant names are kept stable so presentation modules and charts
# share one source of truth.
COLOR_NAVY: str = "#F02BDB"  # legacy alias retained for the neon magenta accent
COLOR_NAVY_SOFT: str = "#0D0A14"
COLOR_BLUE: str = "#8B5CF6"
COLOR_ACCENT: str = "#F02BDB"
COLOR_BACKGROUND: str = "#08070D"
COLOR_BACKGROUND_SOFT: str = "#0D0A14"
COLOR_CARD: str = "#17111F"
COLOR_ELEVATED: str = "#21172B"
COLOR_PINK: str = "#D946EF"
COLOR_VIOLET: str = "#8B5CF6"
COLOR_LAVENDER: str = "#C084FC"
COLOR_SURFACE: str = "rgba(23, 17, 31, 0.72)"
COLOR_BORDER: str = "rgba(255, 255, 255, 0.09)"
COLOR_TEXT: str = "#F8F4FC"
COLOR_TEXT_MUTED: str = "#B8AFC4"
COLOR_TEXT_SUBTLE: str = "#82778E"
COLOR_SUCCESS: str = "#C084FC"
COLOR_WARNING: str = "#C084FC"
COLOR_DANGER: str = "#D946EF"

#: Fixed chart color sequence (neon magenta / electric violet on dark glass).
CHART_COLORS: tuple[str, ...] = (
    "#F02BDB",
    "#8B5CF6",
    "#D946EF",
    "#C084FC",
    "#655B70",
)


# ---------------------------------------------------------------------------
# Settings object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """Immutable application settings resolved from environment + defaults."""

    # --- Paths -------------------------------------------------------------
    project_root: Path = PROJECT_ROOT
    data_dir: Path = DATA_DIR
    vector_db_dir: Path = VECTOR_DB_DIR
    log_dir: Path = LOG_DIR
    faq_path: Path = DATA_DIR / "faqs.json"
    test_queries_path: Path = DATA_DIR / "test_queries.json"
    conversations_path: Path = DATA_DIR / "conversations.csv"
    unanswered_path: Path = DATA_DIR / "unanswered_queries.csv"
    evaluation_results_path: Path = DATA_DIR / "evaluation_results.json"

    # --- Semantic retrieval ------------------------------------------------
    embedding_model_name: str = field(
        default_factory=lambda: _env_str(
            "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    chroma_collection: str = field(
        default_factory=lambda: _env_str("CHROMA_COLLECTION", "campus_faqs")
    )

    # --- Retrieval / confidence -------------------------------------------
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 3))
    keyword_threshold: float = field(
        default_factory=lambda: _env_float("KEYWORD_THRESHOLD", 0.35)
    )
    tfidf_threshold: float = field(
        default_factory=lambda: _env_float("TFIDF_THRESHOLD", 0.25)
    )
    semantic_threshold: float = field(
        default_factory=lambda: _env_float("SEMANTIC_THRESHOLD", 0.45)
    )
    default_algorithm: str = field(
        default_factory=lambda: _env_str("DEFAULT_ALGORITHM", "semantic")
    )

    # --- TF-IDF vectorizer (configurable, consumed in Phase 4) -------------
    tfidf_ngram_range: tuple[int, int] = (1, 2)
    tfidf_sublinear_tf: bool = True
    tfidf_min_df: int = 1
    tfidf_max_features: int | None = 5000
    tfidf_stop_words: str | None = "english"

    # --- Application -------------------------------------------------------
    app_title: str = field(
        default_factory=lambda: _env_str("APP_TITLE", "Campus Service Chatbot")
    )
    app_icon: str = ":material/school:"
    #: Where the sidebar "Back to site" link points (the landing page).
    landing_page_url: str = field(
        default_factory=lambda: _env_str("LANDING_PAGE_URL", "http://localhost:8502")
    )
    log_level: str = field(default_factory=lambda: _env_str("LOG_LEVEL", "INFO").upper())
    anonymous_telemetry: bool = field(
        default_factory=lambda: _env_bool("ANONYMIZED_TELEMETRY", False)
    )

    # --- Convenience -------------------------------------------------------
    categories: tuple[str, ...] = CATEGORIES

    def threshold_for(self, algorithm: str) -> float:
        """Return the confidence threshold for an algorithm identifier."""
        return {
            "keyword": self.keyword_threshold,
            "tfidf": self.tfidf_threshold,
            "semantic": self.semantic_threshold,
        }.get(algorithm, self.semantic_threshold)


#: Module-level singleton. Import this instead of re-reading environment vars.
settings = Settings()


def ensure_directories() -> None:
    """Create every directory the application writes to (idempotent)."""
    for directory in (
        settings.data_dir,
        settings.vector_db_dir,
        settings.log_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def project_path(*parts: str) -> Path:
    """Build an absolute path inside the project root from relative parts."""
    return settings.project_root.joinpath(*parts)
