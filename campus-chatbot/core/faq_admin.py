"""FAQ administration helpers: CSV import/export, backups, id assignment.

Kept out of the Streamlit page so the risky parts (parsing uploaded files,
rewriting ``faqs.json``) are plain functions that can be unit-tested and reused
from a script. The page only renders widgets and calls these.

CSV format
----------
The exported columns are :data:`utils.helpers.FAQ_CSV_COLUMNS`. ``keywords`` and
``paraphrases`` are joined with ``|`` so a value may contain commas. Import
accepts ``|``, ``;`` or ``,`` as separators inside those two fields.

Safety
------
:func:`save_with_backup` copies the current ``faqs.json`` next to itself before
every write and prunes old backups, so an accidental delete can be undone by
copying the backup back.
"""

from __future__ import annotations

import csv
import io
import shutil
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from core.faq_store import (
    DatasetError,
    FAQValidationError,
    normalize_faq,
    next_faq_id,
    save_faqs,
    validate_faqs,
)
from utils.config import CATEGORIES, settings
from utils.helpers import FAQ_CSV_COLUMNS, as_keyword_list, utc_timestamp
from utils.logger import get_logger

log = get_logger(__name__)

BACKUP_KEEP = 5
_REQUIRED_IMPORT_COLUMNS = ("category", "question", "answer")


class FAQAdminError(ValueError):
    """Raised when an import cannot be interpreted."""


def split_values(value: Any) -> list[str]:
    """Split a multi-value CSV cell, preferring the export separator ``|``.

    Exported files join values with ``|``, which lets a single keyword contain a
    comma (``"payment, portal"``) and still round-trip. Hand-written files may
    use ``;`` or ``,`` instead.
    """
    text = str(value or "")
    if "|" in text:
        parts = text.split("|")
    elif ";" in text:
        parts = text.split(";")
    else:
        parts = text.split(",")
    cleaned: list[str] = []
    for part in parts:
        item = part.strip().strip('"').strip()
        if item and item not in cleaned:
            cleaned.append(item)
    return cleaned


def faq_to_row(faq: Mapping[str, Any]) -> dict[str, str]:
    """Flatten one FAQ record into CSV-friendly strings."""
    return {
        "id": str(faq.get("id", "")),
        "category": str(faq.get("category", "")),
        "question": str(faq.get("question", "")),
        "answer": str(faq.get("answer", "")),
        "keywords": "|".join(str(item) for item in faq.get("keywords", [])),
        "paraphrases": "|".join(str(item) for item in faq.get("paraphrases", [])),
    }


def faqs_to_csv_bytes(faqs: Iterable[Mapping[str, Any]]) -> bytes:
    """Serialise FAQ records to UTF-8 CSV bytes for a download button."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(FAQ_CSV_COLUMNS), extrasaction="ignore")
    writer.writeheader()
    for faq in faqs:
        writer.writerow(faq_to_row(faq))
    return buffer.getvalue().encode("utf-8")


def parse_faq_csv(data: bytes | str) -> list[dict[str, Any]]:
    """Parse an uploaded CSV into normalised FAQ records (ids may be empty)."""
    if isinstance(data, bytes):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise FAQAdminError("The file is not valid UTF-8 CSV.") from exc
    else:
        text = data.lstrip("\ufeff")

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise FAQAdminError("The CSV has no header row.")
    header = [str(name).strip() for name in reader.fieldnames]
    missing = [name for name in _REQUIRED_IMPORT_COLUMNS if name not in header]
    if missing:
        raise FAQAdminError(
            "Missing required column(s): " + ", ".join(missing) + ". "
            f"Expected at least: {', '.join(FAQ_CSV_COLUMNS)}."
        )

    records: list[dict[str, Any]] = []
    problems: list[str] = []
    for index, raw in enumerate(reader, start=2):  # row 1 is the header
        row = {str(key).strip(): value for key, value in raw.items() if key is not None}
        record = normalize_faq(
            {
                "id": row.get("id", ""),
                "category": row.get("category", ""),
                "question": row.get("question", ""),
                "answer": row.get("answer", ""),
                "keywords": split_values(row.get("keywords")),
                "paraphrases": split_values(row.get("paraphrases")),
            }
        )
        if not record["question"]:
            problems.append(f"row {index}: empty question")
            continue
        if not record["answer"]:
            problems.append(f"row {index}: empty answer")
            continue
        if record["category"] not in CATEGORIES:
            problems.append(f"row {index}: unknown category {record['category']!r}")
            continue
        if not record["keywords"]:
            problems.append(f"row {index}: empty keywords")
            continue
        records.append(record)

    if problems:
        preview = "; ".join(problems[:8])
        extra = "" if len(problems) <= 8 else f" (+{len(problems) - 8} more)"
        raise FAQAdminError(f"Import rejected: {preview}{extra}")
    if not records:
        raise FAQAdminError("The CSV contains no data rows.")
    return records


def assign_ids(
    existing: Sequence[Mapping[str, Any]], imported: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Give imported records fresh ids; reuse a file id only when it is free."""
    used = {str(faq.get("id", "")) for faq in existing}
    assigned: list[dict[str, Any]] = []
    pool = list(existing)

    for raw in imported:
        record = normalize_faq(raw)
        candidate = record.get("id", "")
        if not candidate or candidate in used:
            candidate = next_faq_id(pool)
        record["id"] = candidate
        used.add(candidate)
        pool.append(record)
        assigned.append(record)
    return assigned


def replace_dataset(imported: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Prepare an imported file as a full replacement dataset (ids filled in)."""
    records = [normalize_faq(raw) for raw in imported]
    return assign_ids([], records)


def backup_faqs_file(
    path: str | Path | None = None, *, keep: int = BACKUP_KEEP
) -> Path | None:
    """Copy ``faqs.json`` to a timestamped sibling; keep the newest ``keep``."""
    target = Path(path) if path else settings.faq_path
    if not target.exists():
        return None

    slug = utc_timestamp().replace(":", "").replace("-", "").replace("T", "_").replace("Z", "")
    backup = target.with_name(f"{target.stem}_backup_{slug}{target.suffix}")
    try:
        shutil.copy2(target, backup)
        backups = sorted(
            target.parent.glob(f"{target.stem}_backup_*{target.suffix}"),
            key=lambda item: item.stat().st_mtime,
        )
        for old in backups[:-keep] if keep > 0 else backups:
            old.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("Could not create FAQ backup: %s", exc)
        return None
    log.info("FAQ backup created at %s", backup)
    return backup


def save_with_backup(
    faqs: Sequence[Mapping[str, Any]], path: str | Path | None = None
) -> tuple[Path, Path | None]:
    """Validate, back up the current file, then write the new dataset."""
    target = Path(path) if path else settings.faq_path
    records = [normalize_faq(faq) for faq in faqs]
    validate_faqs(records)  # fail before touching the file
    backup = backup_faqs_file(target)
    saved = save_faqs(records, target, validate=True)
    return saved, backup


def load_for_admin() -> list[dict[str, Any]]:
    """Load FAQs, converting dataset problems into an admin-friendly error."""
    from core.faq_store import load_faqs

    try:
        return load_faqs()
    except (DatasetError, FAQValidationError) as exc:
        raise FAQAdminError(str(exc)) from exc
