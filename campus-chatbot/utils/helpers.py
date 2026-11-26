"""Small, dependency-light helpers shared across the project.

Nothing here knows about retrieval algorithms; these are pure utilities used by
the datasets, the chatbot engine, logging and the Streamlit pages.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------------------
# Identifiers and timestamps
# ---------------------------------------------------------------------------


def generate_query_id(prefix: str = "q") -> str:
    """Return a short unique query identifier, e.g. ``q_9f2c1ab34d5e``."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def utc_timestamp() -> str:
    """ISO-8601 UTC timestamp with seconds precision (sortable, timezone safe)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def display_timestamp(iso_value: str) -> str:
    """Format an ISO timestamp for the UI; falls back to the raw value."""
    if not iso_value:
        return ""
    try:
        parsed = datetime.fromisoformat(iso_value)
    except ValueError:
        return iso_value
    return parsed.strftime("%d %b %Y, %H:%M")


# ---------------------------------------------------------------------------
# JSON persistence
# ---------------------------------------------------------------------------


def load_json(path: str | Path, default: Any = None) -> Any:
    """Load JSON from ``path``; return ``default`` when missing or invalid."""
    file_path = Path(path)
    if not file_path.exists():
        return default
    try:
        with file_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return default


def save_json(path: str | Path, payload: Any, indent: int = 2) -> Path:
    """Write ``payload`` as UTF-8 JSON (pretty printed) and return the path."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=indent)
        handle.write("\n")
    return file_path


# ---------------------------------------------------------------------------
# Keyword lists
# ---------------------------------------------------------------------------


def as_keyword_list(value: Any) -> list[str]:
    """Normalise keywords/paraphrases from JSON (list or comma string) to a list.

    ``"library, closing, hours"`` -> ``["library", "closing", "hours"]``
    """
    if value is None:
        return []
    if isinstance(value, str):
        parts = re.split(r"[,;|]", value)
    elif isinstance(value, Iterable):
        parts = list(value)
    else:
        parts = [value]
    cleaned: list[str] = []
    for part in parts:
        text = str(part).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned


def unique_preserving_order(items: Sequence[str]) -> list[str]:
    """Deduplicate while keeping the original order (case-sensitive)."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def format_duration(seconds: float | None) -> str:
    """Render a retrieval duration for the UI."""
    if seconds is None:
        return "n/a"
    if seconds < 0.001:
        return f"{seconds * 1_000_000:.0f} µs"
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.2f} s"


def format_score(score: float | None, digits: int = 3) -> str:
    """Render a similarity score (explicitly not a probability)."""
    if score is None or (isinstance(score, float) and math.isnan(score)):
        return "n/a"
    return f"{score:.{digits}f}"


def truncate_text(text: str, max_chars: int = 120) -> str:
    """Shorten text for tables/dropdowns, appending an ellipsis when cut."""
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide without raising on a zero denominator (used by metrics)."""
    if not denominator:
        return default
    return numerator / denominator


# ---------------------------------------------------------------------------
# CSV convenience (FAQ import/export is implemented in Phase 10)
# ---------------------------------------------------------------------------


FAQ_CSV_COLUMNS: tuple[str, ...] = (
    "id",
    "category",
    "question",
    "answer",
    "keywords",
    "paraphrases",
)
