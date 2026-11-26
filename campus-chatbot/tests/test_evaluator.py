"""Tests for the evaluation runner (Phase 9)."""

from __future__ import annotations

import json

import pytest

from core.chatbot_engine import AUTO_MODE
from evaluation.evaluator import (
    EVALUATED_ALGORITHMS,
    run_evaluation,
)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    output = tmp_path_factory.mktemp("eval") / "evaluation_results.json"
    return run_evaluation(persist=True, output_path=output), output


class TestReportStructure:
    def test_all_four_modes_present(self, report) -> None:
        data, _ = report
        assert set(data.algorithms) == set(EVALUATED_ALGORITHMS)
        assert set(EVALUATED_ALGORITHMS) == {"keyword", "tfidf", "semantic", "auto"}

    def test_counts_match_datasets(self, report) -> None:
        data, _ = report
        assert data.dataset["faqs"] == 100
        assert data.dataset["queries"] == 60
        assert data.dataset["categories"] == 10
        assert data.dataset["top_k"] == 3
        for algorithm in data.algorithms.values():
            assert len(algorithm.results) == 60

    def test_metrics_in_valid_range(self, report) -> None:
        data, _ = report
        for algorithm in data.algorithms.values():
            metrics = algorithm.metrics
            for key in ("top1_accuracy", "top3_accuracy", "mrr", "precision_at_3", "recall_at_3", "fallback_rate"):
                assert 0.0 <= metrics[key] <= 1.0, (algorithm.algorithm, key)
            assert metrics["answered"] + round(metrics["fallback_rate"] * 60) == 60
            assert metrics["latency"]["mean_ms"] >= 0.0

    def test_per_category_covers_ten_categories(self, report) -> None:
        data, _ = report
        for algorithm in data.algorithms.values():
            assert len(algorithm.per_category) == 10
            assert sum(group["total_queries"] for group in algorithm.per_category.values()) == 60

    def test_comparison_sorted_by_top1(self, report) -> None:
        data, _ = report
        values = [row["top1_accuracy"] for row in data.comparison]
        assert values == sorted(values, reverse=True)
        assert len(data.comparison) == 4

    def test_semantic_beats_keyword(self, report) -> None:
        data, _ = report
        semantic = data.algorithms["semantic"].metrics
        keyword = data.algorithms["keyword"].metrics
        assert semantic["top1_accuracy"] >= keyword["top1_accuracy"]
        assert semantic["mrr"] >= keyword["mrr"]
        assert semantic["top3_accuracy"] >= 0.95

    def test_auto_answers_every_query_on_this_dataset(self, report) -> None:
        data, _ = report
        auto = data.algorithms[AUTO_MODE]
        resolved = {result.resolved_algorithm for result in auto.results if result.resolved_algorithm}
        assert resolved <= {"keyword", "tfidf", "semantic"}
        # Where semantic is not confident, at least one lexical retriever still
        # clears its threshold on this corpus, so auto never has to fall back.
        assert auto.metrics["fallback_rate"] == 0.0
        assert all(result.is_confident for result in auto.results)
        assert all(result.retrieved_ids for result in auto.results)


class TestPersistence:
    def test_json_written_and_reloadable(self, report) -> None:
        data, output = report
        assert output.exists()
        payload = json.loads(output.read_text(encoding="utf-8"))
        assert payload["generated_at"] == data.generated_at
        assert payload["dataset"]["queries"] == 60
        assert len(payload["algorithms"]["semantic"]["per_query"]) == 60
        assert payload["algorithms"]["semantic"]["label"] == "Semantic (MiniLM)"
        # metrics survive the round trip unchanged
        assert payload["algorithms"]["tfidf"]["metrics"]["top1_accuracy"] == (
            data.algorithms["tfidf"].metrics["top1_accuracy"]
        )

    def test_persist_false_writes_nothing(self, tmp_path, report) -> None:
        _, _ = report
        target = tmp_path / "should_not_exist.json"
        run_evaluation(persist=False, output_path=target, algorithms=("keyword",))
        assert not target.exists()


class TestExactSmallCase:
    """A three-FAQ corpus where the correct answer is hand-checkable."""

    @pytest.fixture()
    def small(self):
        faqs = [
            {
                "id": "FAQ001",
                "category": "Hostel Complaints",
                "question": "How do I report a broken fan in the hostel?",
                "answer": "Use the hostel complaint register.",
                "keywords": ["fan", "hostel", "repair"],
                "paraphrases": ["my hostel fan is broken"],
            },
            {
                "id": "FAQ002",
                "category": "Library Timings",
                "question": "What are the library closing hours?",
                "answer": "The library closes at 10 PM.",
                "keywords": ["library", "closing", "hours"],
                "paraphrases": ["when does the library shut"],
            },
            {
                "id": "FAQ003",
                "category": "Fee Payments",
                "question": "When is the fee payment deadline?",
                "answer": "Fees are due on the 10th.",
                "keywords": ["fee", "deadline", "payment"],
                "paraphrases": ["last date to pay fees"],
            },
        ]
        queries = [
            {
                "id": "TQ001",
                "query": "hostel fan repair complaint",
                "expected_faq_id": "FAQ001",
                "category": "Hostel Complaints",
            },
            {
                "id": "TQ002",
                "query": "library closing hours",
                "expected_faq_id": "FAQ002",
                "category": "Library Timings",
            },
        ]
        return faqs, queries

    def test_perfect_retrieval_metrics(self, small) -> None:
        faqs, queries = small
        report = run_evaluation(
            faqs,
            queries,
            algorithms=("keyword",),
            thresholds={"keyword": 0.05, "tfidf": 0.05, "semantic": 0.05},
            persist=False,
        )
        metrics = report.algorithms["keyword"].metrics
        assert metrics["total_queries"] == 2
        assert metrics["answered"] == 2
        assert metrics["top1_accuracy"] == 1.0
        assert metrics["top3_accuracy"] == 1.0
        assert metrics["mrr"] == 1.0
        assert metrics["recall_at_3"] == 1.0
        # Two correct results in two queries, each ranked first of three slots.
        # Metrics are stored rounded to 4 dp, hence the tolerance.
        assert metrics["precision_at_3"] == pytest.approx(1 / 3, abs=1e-4)
        assert metrics["fallback_rate"] == 0.0

    def test_fallback_is_counted_when_threshold_impossible(self, small) -> None:
        faqs, queries = small
        # A threshold above the maximum possible score (1.0) forces fallbacks.
        report = run_evaluation(
            faqs,
            queries,
            algorithms=("keyword",),
            thresholds={"keyword": 1.01, "tfidf": 1.01, "semantic": 1.01},
            persist=False,
        )
        metrics = report.algorithms["keyword"].metrics
        assert metrics["fallback_rate"] == 1.0
        assert metrics["answered"] == 0
        # Ranking quality is still measured even when the system would decline.
        assert metrics["top1_accuracy"] == 1.0

    def test_auto_fallback_records_no_candidates(self, small) -> None:
        faqs, queries = small
        report = run_evaluation(
            faqs,
            queries,
            algorithms=("auto",),
            thresholds={"keyword": 1.01, "tfidf": 1.01, "semantic": 1.01},
            persist=False,
        )
        auto = report.algorithms["auto"]
        assert auto.metrics["fallback_rate"] == 1.0
        for result in auto.results:
            assert result.is_fallback is True
            assert result.resolved_algorithm is None
            assert result.retrieved_ids == []
            assert result.rank_of_expected is None

    def test_per_category_breakdown_small(self, small) -> None:
        faqs, queries = small
        report = run_evaluation(
            faqs,
            queries,
            algorithms=("keyword",),
            thresholds={"keyword": 0.05},
            persist=False,
        )
        groups = report.algorithms["keyword"].per_category
        assert set(groups) == {"Hostel Complaints", "Library Timings"}
        assert all(group["total_queries"] == 1 for group in groups.values())
        assert all(group["top1_accuracy"] == 1.0 for group in groups.values())
