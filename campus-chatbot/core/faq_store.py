"""Loading, validation and persistence for the FAQ knowledge base.

This is the single access point to ``data/faqs.json`` and
``data/test_queries.json``. Retrieval modules, the evaluation framework and the
FAQ management page all use these functions, which keeps the data contract in
one place.

Dataset record schema (``data/faqs.json``)
------------------------------------------
{
  "id": "FAQ001",              # unique, stable identifier
  "category": "Hostel Complaints",
  "question": "How do I ...?",  # canonical FAQ question
  "answer": "Raise a ...",      # answer shown to students
  "keywords": ["hostel", ...],  # keyword-matching signal
  "paraphrases": ["...", "..."]  # alternative phrasings
}

Validation rules
----------------
* top level must be a list of objects (a ``{"faqs": [...]}`` wrapper is also
  accepted when reading, for hand-edited files);
* every required field must be present;
* ``id`` must be unique and non-empty; category must be in the known list;
* question and answer must be non-empty; keywords must be a non-empty list.

Run ``python -m core.faq_store`` to validate the bundled datasets.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from utils.config import CATEGORIES, settings
from utils.helpers import as_keyword_list, load_json, save_json
from utils.logger import get_logger

log = get_logger(__name__)

REQUIRED_FAQ_FIELDS: tuple[str, ...] = (
    "id",
    "category",
    "question",
    "answer",
    "keywords",
    "paraphrases",
)

REQUIRED_TEST_QUERY_FIELDS: tuple[str, ...] = ("id", "query", "expected_faq_id")

_FAQ_ID_PATTERN = re.compile(r"^FAQ(\d{3,})$")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DatasetError(ValueError):
    """Raised when a dataset file is missing or malformed."""


class FAQValidationError(DatasetError):
    """Raised when FAQ records violate the schema; carries per-record messages."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        preview = "\n".join(f"  - {error}" for error in self.errors[:10])
        extra = "" if len(self.errors) <= 10 else f"\n  ... and {len(self.errors) - 10} more"
        super().__init__(f"FAQ dataset validation failed:\n{preview}{extra}")


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def normalize_faq(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a clean copy of one FAQ record with consistent types.

    Unknown keys are preserved (so extra metadata added by hand survives a
    round trip), but the required fields are always normalised.
    """
    cleaned: dict[str, Any] = dict(record)
    cleaned["id"] = str(record.get("id", "")).strip()
    cleaned["category"] = str(record.get("category", "")).strip()
    cleaned["question"] = " ".join(str(record.get("question", "")).split())
    cleaned["answer"] = " ".join(str(record.get("answer", "")).split())
    cleaned["keywords"] = as_keyword_list(record.get("keywords"))
    cleaned["paraphrases"] = [
        " ".join(str(p).split())
        for p in as_keyword_list(record.get("paraphrases"))
        if str(p).strip()
    ]
    return cleaned


def normalize_test_query(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a clean copy of one evaluation query record."""
    cleaned: dict[str, Any] = dict(record)
    cleaned["id"] = str(record.get("id", "")).strip()
    cleaned["query"] = " ".join(str(record.get("query", "")).split())
    expected = record.get("expected_faq_id")
    cleaned["expected_faq_id"] = str(expected).strip() if expected else ""
    if "category" in record and record["category"]:
        cleaned["category"] = str(record["category"]).strip()
    return cleaned


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_faqs(faqs: Sequence[Mapping[str, Any]]) -> None:
    """Validate FAQ records; raise :class:`FAQValidationError` on any problem."""
    errors: list[str] = []
    if not isinstance(faqs, Sequence) or isinstance(faqs, (str, bytes)):
        raise FAQValidationError(["FAQ dataset must be a list of records"])

    seen_ids: set[str] = set()
    seen_questions: dict[str, str] = {}

    for index, raw in enumerate(faqs):
        label = f"record #{index + 1}"
        if not isinstance(raw, Mapping):
            errors.append(f"{label}: must be a JSON object")
            continue

        record = normalize_faq(raw)
        faq_id = record["id"]
        if faq_id:
            label = faq_id
        else:
            errors.append(f"{label}: missing id")

        for field in REQUIRED_FAQ_FIELDS:
            if field not in raw:
                errors.append(f"{label}: missing required field '{field}'")

        if faq_id:
            if faq_id in seen_ids:
                errors.append(f"{label}: duplicate id")
            seen_ids.add(faq_id)

        if not record["category"]:
            errors.append(f"{label}: category is empty")
        elif record["category"] not in CATEGORIES:
            errors.append(
                f"{label}: unknown category '{record['category']}' "
                f"(expected one of {', '.join(CATEGORIES)})"
            )

        if not record["question"]:
            errors.append(f"{label}: question is empty")
        else:
            key = record["question"].lower()
            if key in seen_questions:
                errors.append(
                    f"{label}: duplicate question (same as {seen_questions[key]})"
                )
            else:
                seen_questions[key] = faq_id

        if not record["answer"]:
            errors.append(f"{label}: answer is empty")

        if not record["keywords"]:
            errors.append(f"{label}: keywords must be a non-empty list")

    if errors:
        raise FAQValidationError(errors)


def validate_test_queries(
    test_queries: Sequence[Mapping[str, Any]],
    faqs: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Validate evaluation queries, optionally checking expected IDs exist."""
    errors: list[str] = []
    valid_ids = {normalize_faq(f)["id"] for f in faqs} if faqs is not None else None
    seen: set[str] = set()

    for index, raw in enumerate(test_queries):
        label = f"query #{index + 1}"
        if not isinstance(raw, Mapping):
            errors.append(f"{label}: must be a JSON object")
            continue

        record = normalize_test_query(raw)
        if record["id"]:
            label = record["id"]
        for field in REQUIRED_TEST_QUERY_FIELDS:
            if field not in raw:
                errors.append(f"{label}: missing required field '{field}'")

        if record["id"]:
            if record["id"] in seen:
                errors.append(f"{label}: duplicate id")
            seen.add(record["id"])

        if not record["query"]:
            errors.append(f"{label}: query text is empty")

        if not record["expected_faq_id"]:
            errors.append(f"{label}: expected_faq_id is empty")
        elif valid_ids is not None and record["expected_faq_id"] not in valid_ids:
            errors.append(
                f"{label}: expected_faq_id '{record['expected_faq_id']}' "
                "does not exist in the FAQ dataset"
            )

    if errors:
        raise FAQValidationError(errors)


# ---------------------------------------------------------------------------
# Loading / saving
# ---------------------------------------------------------------------------


def _extract_list(payload: Any, key: str, path: Path) -> list[dict[str, Any]]:
    """Accept either a bare list or a ``{key: [...]}`` wrapper."""
    if isinstance(payload, list):
        return [normalize_faq(item) for item in payload]
    if isinstance(payload, dict) and isinstance(payload.get(key), list):
        return [normalize_faq(item) for item in payload[key]]
    raise DatasetError(
        f"{path} must contain a JSON list (or an object with a '{key}' list)."
    )


def load_faqs(
    path: str | Path | None = None,
    *,
    validate: bool = True,
) -> list[dict[str, Any]]:
    """Load FAQ records, normalised and (by default) validated."""
    faq_path = Path(path) if path else settings.faq_path
    payload = load_json(faq_path)
    if payload is None:
        raise DatasetError(
            f"FAQ dataset not found or unreadable: {faq_path}. "
            "Run the project setup so data/faqs.json exists."
        )
    faqs = _extract_list(payload, "faqs", faq_path)
    if validate:
        validate_faqs(faqs)
    log.debug("Loaded %d FAQs from %s", len(faqs), faq_path)
    return faqs


def save_faqs(
    faqs: Iterable[Mapping[str, Any]],
    path: str | Path | None = None,
    *,
    validate: bool = True,
) -> Path:
    """Validate and persist FAQ records as pretty-printed JSON."""
    faq_path = Path(path) if path else settings.faq_path
    records = [normalize_faq(record) for record in faqs]
    if validate:
        validate_faqs(records)
    saved = save_json(faq_path, records)
    log.info("Saved %d FAQs to %s", len(records), saved)
    return saved


def load_test_queries(
    path: str | Path | None = None,
    *,
    faqs: Sequence[Mapping[str, Any]] | None = None,
    validate: bool = True,
) -> list[dict[str, Any]]:
    """Load the paraphrased evaluation queries."""
    query_path = Path(path) if path else settings.test_queries_path
    payload = load_json(query_path)
    if payload is None:
        raise DatasetError(f"Test query dataset not found: {query_path}")

    if isinstance(payload, dict) and isinstance(payload.get("queries"), list):
        raw_records = payload["queries"]
    elif isinstance(payload, list):
        raw_records = payload
    else:
        raise DatasetError(f"{query_path} must contain a list of test queries.")

    records = [normalize_test_query(item) for item in raw_records]
    if validate:
        validate_test_queries(records, faqs=faqs)
    log.debug("Loaded %d test queries from %s", len(records), query_path)
    return records


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------


def get_faq_by_id(
    faqs: Sequence[Mapping[str, Any]], faq_id: str
) -> dict[str, Any] | None:
    """Return the FAQ with ``faq_id`` or ``None``."""
    for record in faqs:
        if record.get("id") == faq_id:
            return dict(record)
    return None


def faqs_by_category(
    faqs: Sequence[Mapping[str, Any]], category: str
) -> list[dict[str, Any]]:
    """Return all FAQs in a category (case-insensitive match)."""
    target = category.strip().lower()
    return [dict(record) for record in faqs if record.get("category", "").lower() == target]


def categories_in_use(faqs: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return categories present in the dataset, in the canonical order."""
    present = {str(record.get("category", "")).strip() for record in faqs}
    ordered = [category for category in CATEGORIES if category in present]
    extra = sorted(present - set(CATEGORIES))
    return ordered + [name for name in extra if name]


def next_faq_id(faqs: Sequence[Mapping[str, Any]]) -> str:
    """Return the next unused ``FAQ###`` identifier."""
    highest = 0
    for record in faqs:
        match = _FAQ_ID_PATTERN.match(str(record.get("id", "")))
        if match:
            highest = max(highest, int(match.group(1)))
    width = max(3, len(str(highest + 1)))
    return f"FAQ{highest + 1:0{width}d}"


def dataset_summary(faqs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return counts useful for the dashboard and for validation output."""
    category_counts = Counter(str(record.get("category", "")) for record in faqs)
    keyword_total = sum(len(record.get("keywords", [])) for record in faqs)
    return {
        "total_faqs": len(faqs),
        "total_categories": len(category_counts),
        "category_counts": dict(sorted(category_counts.items())),
        "average_keywords": round(keyword_total / len(faqs), 2) if faqs else 0.0,
    }


def _main() -> int:
    """Validate the bundled datasets and print a short summary."""
    faqs = load_faqs()
    queries = load_test_queries(faqs=faqs)
    summary = dataset_summary(faqs)

    print("FAQ dataset OK")
    print(f"  records     : {summary['total_faqs']}")
    print(f"  categories  : {summary['total_categories']}")
    print(f"  avg keywords: {summary['average_keywords']}")
    for category, count in summary["category_counts"].items():
        print(f"    {category:<24} {count:>3}")
    print(f"Test queries OK: {len(queries)} paraphrased queries")
    print(f"  unique expected FAQs: {len({q['expected_faq_id'] for q in queries})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
