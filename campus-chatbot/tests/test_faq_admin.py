"""Tests for FAQ administration helpers (Phase 12)."""

from __future__ import annotations

import os
import time
import json

import pytest

from core.faq_admin import (
    FAQAdminError,
    assign_ids,
    backup_faqs_file,
    faq_to_row,
    faqs_to_csv_bytes,
    parse_faq_csv,
    replace_dataset,
    save_with_backup,
)
from core.faq_store import load_faqs, save_faqs


@pytest.fixture()
def sample_faqs(tmp_path):
    faqs = [
        {
            "id": "FAQ001",
            "category": "Library Timings",
            "question": "What are the library closing hours?",
            "answer": "The library closes at 10 PM.",
            "keywords": ["library", "closing", "hours"],
            "paraphrases": ["when does the library shut"],
        },
        {
            "id": "FAQ002",
            "category": "Fee Payments",
            "question": "How do I pay my fees online?",
            "answer": "Use the student portal, fee payment section.",
            "keywords": ["fee", "online", "payment, portal"],
            "paraphrases": ["pay fees through UPI", "online fee payment"],
        },
    ]
    return faqs


class TestCsvRoundTrip:
    def test_export_then_import(self, sample_faqs) -> None:
        data = faqs_to_csv_bytes(sample_faqs)
        assert data.startswith(b"id,category,question,answer,keywords,paraphrases")
        parsed = parse_faq_csv(data)
        assert parsed == sample_faqs

    def test_keywords_with_comma_survive(self, sample_faqs) -> None:
        parsed = parse_faq_csv(faqs_to_csv_bytes(sample_faqs))
        assert "payment, portal" in parsed[1]["keywords"]

    def test_row_shape(self, sample_faqs) -> None:
        row = faq_to_row(sample_faqs[0])
        assert row["keywords"] == "library|closing|hours"
        assert row["paraphrases"] == "when does the library shut"

    def test_paraphrases_split_on_semicolon(self) -> None:
        csv_text = (
            "id,category,question,answer,keywords,paraphrases\n"
            'FAQ900,Attendance,How is attendance counted?,Per subject.,'
            '"attendance; theory","lab attendance; theory attendance"\n'
        )
        parsed = parse_faq_csv(csv_text)
        assert parsed[0]["keywords"] == ["attendance", "theory"]
        assert parsed[0]["paraphrases"] == ["lab attendance", "theory attendance"]

    def test_bom_is_tolerated(self, sample_faqs) -> None:
        data = b"\xef\xbb\xbf" + faqs_to_csv_bytes(sample_faqs)
        assert len(parse_faq_csv(data)) == 2


class TestImportErrors:
    def test_missing_columns(self) -> None:
        with pytest.raises(FAQAdminError, match="Missing required column"):
            parse_faq_csv("id,question\nFAQ1,Why?\n")

    def test_no_header(self) -> None:
        with pytest.raises(FAQAdminError, match="no header"):
            parse_faq_csv(b"")

    def test_unknown_category(self) -> None:
        csv_text = (
            "id,category,question,answer,keywords\n"
            "FAQ900,Space Travel,How do I book a rocket?,Ask NASA.,rocket\n"
        )
        with pytest.raises(FAQAdminError, match="unknown category"):
            parse_faq_csv(csv_text)

    def test_empty_question(self) -> None:
        csv_text = (
            "id,category,question,answer,keywords\n"
            "FAQ900,Attendance,,Answer text,attendance\n"
        )
        with pytest.raises(FAQAdminError, match="empty question"):
            parse_faq_csv(csv_text)

    def test_empty_file_body(self) -> None:
        with pytest.raises(FAQAdminError, match="no data rows"):
            parse_faq_csv("id,category,question,answer,keywords\n")

    def test_invalid_encoding(self) -> None:
        with pytest.raises(FAQAdminError, match="UTF-8"):
            parse_faq_csv(b"\xff\xfe\x00bad")


class TestIdAssignment:
    def test_new_ids_are_sequential(self, sample_faqs) -> None:
        imported = [
            {"category": "Attendance", "question": "Q3?", "answer": "A3", "keywords": ["k"]},
            {"category": "Attendance", "question": "Q4?", "answer": "A4", "keywords": ["k"]},
        ]
        assigned = assign_ids(sample_faqs, imported)
        assert [record["id"] for record in assigned] == ["FAQ003", "FAQ004"]

    def test_conflicting_id_is_replaced(self, sample_faqs) -> None:
        imported = [
            {"id": "FAQ001", "category": "Attendance", "question": "Q?", "answer": "A", "keywords": ["k"]}
        ]
        assigned = assign_ids(sample_faqs, imported)
        assert assigned[0]["id"] == "FAQ003"

    def test_free_id_is_kept(self, sample_faqs) -> None:
        imported = [
            {"id": "FAQ500", "category": "Attendance", "question": "Q?", "answer": "A", "keywords": ["k"]}
        ]
        assert assign_ids(sample_faqs, imported)[0]["id"] == "FAQ500"

    def test_replace_dataset_fills_missing_ids(self, sample_faqs) -> None:
        records = replace_dataset([{**sample_faqs[0], "id": ""}])
        assert records[0]["id"] == "FAQ001"


class TestBackupAndSave:
    def test_backup_copies_file_and_prunes(self, tmp_path, sample_faqs) -> None:
        target = tmp_path / "faqs.json"
        save_faqs(sample_faqs, target)
        # Create four older backups with distinct mtimes.
        for index in range(4):
            old = tmp_path / f"faqs_backup_2026010{index}_000000.json"
            old.write_text("{}", encoding="utf-8")
            stamp = time.time() - (index + 1) * 60
            os.utime(old, (stamp, stamp))

        created = backup_faqs_file(target, keep=2)
        assert created is not None and created.exists()
        assert created.read_text(encoding="utf-8") == target.read_text(encoding="utf-8")
        backups = list(tmp_path.glob("faqs_backup_*.json"))
        assert len(backups) == 2

    def test_backup_missing_file_returns_none(self, tmp_path) -> None:
        assert backup_faqs_file(tmp_path / "absent.json") is None

    def test_save_with_backup_writes_and_validates(self, tmp_path, sample_faqs) -> None:
        target = tmp_path / "faqs.json"
        save_faqs(sample_faqs, target)
        updated = [dict(sample_faqs[0]), dict(sample_faqs[1])]
        updated[0]["answer"] = "The library closes at 11 PM during exams."

        saved, backup = save_with_backup(updated, target)
        assert saved == target
        assert backup is not None and backup.exists()
        written = json.loads(target.read_text(encoding="utf-8"))
        assert written[0]["answer"].endswith("during exams.")
        assert json.loads(backup.read_text(encoding="utf-8"))[0]["answer"].endswith("10 PM.")

    def test_invalid_dataset_is_rejected_before_writing(self, tmp_path, sample_faqs) -> None:
        target = tmp_path / "faqs.json"
        save_faqs(sample_faqs, target)
        before = target.read_text(encoding="utf-8")
        broken = [dict(sample_faqs[0], category="Not A Category")]
        with pytest.raises(Exception):
            save_with_backup(broken, target)
        assert target.read_text(encoding="utf-8") == before


class TestRealDatasetStillValid:
    def test_export_real_faqs_round_trips(self) -> None:
        faqs = load_faqs()
        parsed = parse_faq_csv(faqs_to_csv_bytes(faqs))
        assert len(parsed) == 100
        assert parsed[10]["id"] == "FAQ011"
