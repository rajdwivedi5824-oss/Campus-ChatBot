"""Hand-checked tests for the evaluation metrics (Phase 9)."""

from __future__ import annotations

import pytest

from evaluation.metrics import (
    fallback_rate,
    hit_at_k,
    latency_stats,
    mean_precision_at_k,
    mean_recall_at_k,
    mean_reciprocal_rank,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize,
    top1_accuracy,
    top_k_accuracy,
)


class TestPrecisionRecall:
    def test_expected_first_of_three(self) -> None:
        # Retrieved A first, one relevant id, k=3 -> 1 hit / 3 slots.
        assert precision_at_k(["A", "B", "C"], ["A"], 3) == pytest.approx(1 / 3)
        assert recall_at_k(["A", "B", "C"], ["A"], 3) == 1.0

    def test_expected_second(self) -> None:
        assert precision_at_k(["B", "A", "C"], ["A"], 3) == pytest.approx(1 / 3)
        assert recall_at_k(["B", "A", "C"], ["A"], 3) == 1.0

    def test_miss_scores_zero(self) -> None:
        assert precision_at_k(["B", "C", "D"], ["A"], 3) == 0.0
        assert recall_at_k(["B", "C", "D"], ["A"], 3) == 0.0

    def test_top1_precision_of_hit(self) -> None:
        assert precision_at_k(["A", "B"], ["A"], 1) == 1.0

    def test_two_relevant_of_three(self) -> None:
        assert precision_at_k(["X", "A", "B"], ["A", "B"], 3) == pytest.approx(2 / 3)
        assert recall_at_k(["X", "A", "B"], ["A", "B"], 3) == 1.0

    def test_half_recall(self) -> None:
        assert recall_at_k(["A", "B", "C"], ["A", "Z"], 3) == 0.5

    def test_k_larger_than_results(self) -> None:
        # Standard P@k denominator: one hit, three slots => 1/3.
        assert precision_at_k(["A"], ["A"], 3) == pytest.approx(1 / 3)
        assert recall_at_k(["A"], ["A"], 3) == 1.0

    def test_empty_inputs_are_safe(self) -> None:
        assert precision_at_k([], ["A"], 3) == 0.0
        assert recall_at_k(["A"], [], 3) == 0.0
        assert precision_at_k(["A"], ["A"], 0) == 0.0
        assert recall_at_k(["A"], ["A"], 0) == 0.0

    def test_duplicate_retrieved_ids_count_once(self) -> None:
        assert precision_at_k(["A", "A", "B"], ["A"], 3) == pytest.approx(1 / 3)

    def test_hit_at_k(self) -> None:
        assert hit_at_k(["A", "B"], ["B"], 2) is True
        assert hit_at_k(["A", "B"], ["B"], 1) is False
        assert hit_at_k([], ["A"], 3) is False


class TestRankingMetrics:
    def test_reciprocal_rank_positions(self) -> None:
        assert reciprocal_rank(["A", "B"], ["A"]) == 1.0
        assert reciprocal_rank(["B", "A"], ["A"]) == 0.5
        assert reciprocal_rank(["B", "C", "A"], ["A"]) == pytest.approx(1 / 3)
        assert reciprocal_rank(["B", "C", "D"], ["A"]) == 0.0
        assert reciprocal_rank([], ["A"]) == 0.0

    def test_top1_accuracy_hand_checked(self) -> None:
        runs = [
            (["A", "B"], ["A"]),   # hit
            (["B", "A"], ["A"]),   # second
            (["A", "C"], ["A"]),   # hit
        ]
        assert top1_accuracy(runs) == pytest.approx(2 / 3)

    def test_top3_accuracy_hand_checked(self) -> None:
        runs = [
            (["A", "B"], ["A"]),        # rank 1
            (["X", "Y", "A"], ["A"]),   # rank 3
            (["X", "Y"], ["A"]),        # miss
            (["X", "Y", "Z", "A"], ["A"]),  # rank 4, outside top 3
        ]
        assert top_k_accuracy(runs, 3) == pytest.approx(2 / 4)

    def test_mrr_hand_checked(self) -> None:
        runs = [
            (["A"], ["A"]),          # 1.0
            (["B", "A"], ["A"]),     # 0.5
        ]
        assert mean_reciprocal_rank(runs) == pytest.approx(0.75)

    def test_mean_precision_and_recall(self) -> None:
        runs = [
            (["A", "B", "C"], ["A"]),   # P 1/3, R 1
            (["X", "Y", "Z"], ["Q"]),   # P 0,   R 0
        ]
        assert mean_precision_at_k(runs, 3) == pytest.approx(1 / 6)
        assert mean_recall_at_k(runs, 3) == pytest.approx(0.5)

    def test_empty_runs(self) -> None:
        assert top1_accuracy([]) == 0.0
        assert top_k_accuracy([], 3) == 0.0
        assert mean_reciprocal_rank([]) == 0.0
        assert mean_precision_at_k([], 3) == 0.0
        assert mean_recall_at_k([], 3) == 0.0


class TestFallbackAndLatency:
    def test_fallback_rate_hand_checked(self) -> None:
        assert fallback_rate([True, False, False, True]) == 0.5
        assert fallback_rate([True, True]) == 0.0
        assert fallback_rate([False]) == 1.0
        assert fallback_rate([]) == 0.0

    def test_percentile_linear_interpolation(self) -> None:
        assert percentile([], 50) == 0.0
        assert percentile([7.0], 95) == 7.0
        assert percentile([10, 20, 30, 40], 50) == pytest.approx(25.0)
        assert percentile([10, 20, 30, 40], 0) == 10.0
        assert percentile([10, 20, 30, 40], 100) == 40.0

    def test_latency_stats(self) -> None:
        stats = latency_stats([1.0, 2.0, 3.0, 4.0])
        assert stats == {
            "mean_ms": 2.5,
            "median_ms": 2.5,
            "p95_ms": 3.85,
            "max_ms": 4.0,
        }

    def test_latency_stats_empty(self) -> None:
        assert latency_stats([]) == {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}


class TestSummarize:
    def test_bundle_contains_all_metrics(self) -> None:
        runs = [(["A", "B", "C"], ["A"]), (["X", "Y"], ["A"])]
        summary = summarize(runs, [True, False], k=3, latencies=[1.0, 3.0])
        assert summary["total_queries"] == 2
        assert summary["answered"] == 1
        assert summary["top1_accuracy"] == 0.5
        assert summary["top3_accuracy"] == 0.5
        assert summary["mrr"] == 0.5
        assert summary["precision_at_3"] == pytest.approx(1 / 6, abs=1e-4)
        assert summary["recall_at_3"] == 0.5
        assert summary["fallback_rate"] == 0.5
        assert summary["latency"]["mean_ms"] == 2.0
