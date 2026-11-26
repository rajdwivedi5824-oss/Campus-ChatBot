"""Evaluation runner: all algorithms over the paraphrased query set.

Runs keyword, TF-IDF, semantic and auto mode against ``data/test_queries.json``,
computes the metrics from :mod:`evaluation.metrics`, adds per-category and
latency breakdowns, and persists everything to
``data/evaluation_results.json``.

Auto mode is evaluated by asking the engine (so its fallback decision is the
real one) and then taking the ranked list from the algorithm it resolved to.
When auto falls back, no candidate list is credited - the system declined to
answer, and accuracy metrics must not reward a sub-threshold guess.

CLI::

    python -m evaluation.evaluator
    python -m evaluation.evaluator --top-k 3 --output data/evaluation_results.json
"""

from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from core.chatbot_engine import ALGORITHM_LABELS, ALGORITHMS, AUTO_MODE, ChatbotEngine
from core.faq_store import load_faqs, load_test_queries
from evaluation.metrics import summarize
from utils.config import settings
from utils.helpers import save_json, utc_timestamp
from utils.logger import get_logger

log = get_logger(__name__)

EVALUATED_ALGORITHMS: tuple[str, ...] = (*ALGORITHMS, AUTO_MODE)


@dataclass
class QueryResult:
    """One query judged under one algorithm."""

    query_id: str
    query: str
    category: str
    expected_faq_id: str
    algorithm: str
    resolved_algorithm: str | None
    retrieved_ids: list[str]
    best_faq_id: str | None
    best_score: float
    threshold: float
    is_confident: bool
    retrieval_time_ms: float
    rank_of_expected: int | None

    @property
    def is_fallback(self) -> bool:
        return not self.is_confident

    @property
    def is_hit_at_1(self) -> bool:
        return self.rank_of_expected == 1

    @property
    def is_hit_at_3(self) -> bool:
        return self.rank_of_expected is not None and self.rank_of_expected <= 3

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query": self.query,
            "category": self.category,
            "expected_faq_id": self.expected_faq_id,
            "algorithm": self.algorithm,
            "resolved_algorithm": self.resolved_algorithm,
            "retrieved_ids": list(self.retrieved_ids),
            "best_faq_id": self.best_faq_id,
            "best_score": round(self.best_score, 4),
            "threshold": self.threshold,
            "is_confident": self.is_confident,
            "is_fallback": self.is_fallback,
            "rank_of_expected": self.rank_of_expected,
            "retrieval_time_ms": round(self.retrieval_time_ms, 3),
        }


@dataclass
class AlgorithmReport:
    """Metrics, category breakdown and raw results for one algorithm."""

    algorithm: str
    label: str
    metrics: dict[str, Any]
    per_category: dict[str, dict[str, Any]]
    results: list[QueryResult] = field(default_factory=list)

    @property
    def misses(self) -> list[QueryResult]:
        return [result for result in self.results if not result.is_hit_at_1]

    def to_dict(self, *, include_results: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "label": self.label,
            "metrics": self.metrics,
            "per_category": self.per_category,
            "misses": [result.to_dict() for result in self.misses],
        }
        if include_results:
            payload["per_query"] = [result.to_dict() for result in self.results]
        return payload


@dataclass
class EvaluationReport:
    """Complete evaluation run, ready to persist or render."""

    generated_at: str
    top_k: int
    dataset: dict[str, Any]
    thresholds: dict[str, float]
    algorithms: dict[str, AlgorithmReport]
    comparison: list[dict[str, Any]]

    def to_dict(self, *, include_results: bool = True) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "top_k": self.top_k,
            "dataset": self.dataset,
            "thresholds": self.thresholds,
            "comparison": self.comparison,
            "algorithms": {
                name: report.to_dict(include_results=include_results)
                for name, report in self.algorithms.items()
            },
        }

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else settings.evaluation_results_path
        saved = save_json(target, self.to_dict())
        log.info("Evaluation results written to %s", saved)
        return saved


def _rank_of(expected: str, retrieved: Sequence[str]) -> int | None:
    try:
        return list(retrieved).index(expected) + 1
    except ValueError:
        return None


def _evaluate_algorithm(
    engine: ChatbotEngine, queries: Sequence[Mapping[str, Any]], algorithm: str
) -> list[QueryResult]:
    results: list[QueryResult] = []
    for item in queries:
        query_text = str(item["query"])
        expected = str(item["expected_faq_id"])
        category = str(item.get("category") or "")

        if algorithm == AUTO_MODE:
            answer = engine.ask(query_text, algorithm=AUTO_MODE)
            resolved = answer.resolved_algorithm
            if resolved:
                retrieval = engine.get_retriever(resolved).search(query_text)
                retrieved = retrieval.top_k_ids
                score = retrieval.best_score
                threshold = retrieval.threshold
            else:
                retrieved = []
                score = 0.0
                threshold = 0.0
            confident = not answer.is_fallback
            latency = answer.response_time_ms
        else:
            retrieval = engine.retrieve(query_text, algorithm)
            resolved = algorithm
            retrieved = retrieval.top_k_ids
            score = retrieval.best_score
            threshold = retrieval.threshold
            confident = retrieval.is_confident
            latency = retrieval.retrieval_time_ms

        results.append(
            QueryResult(
                query_id=str(item.get("id", "")),
                query=query_text,
                category=category,
                expected_faq_id=expected,
                algorithm=algorithm,
                resolved_algorithm=resolved,
                retrieved_ids=list(retrieved),
                best_faq_id=retrieved[0] if retrieved else None,
                best_score=float(score),
                threshold=float(threshold),
                is_confident=bool(confident),
                retrieval_time_ms=float(latency),
                rank_of_expected=_rank_of(expected, retrieved),
            )
        )
    return results


def _metrics_for(results: Sequence[QueryResult], k: int) -> dict[str, Any]:
    runs = [(result.retrieved_ids, [result.expected_faq_id]) for result in results]
    confidences = [result.is_confident for result in results]
    latencies = [result.retrieval_time_ms for result in results]
    return summarize(runs, confidences, k=k, latencies=latencies)


def _per_category(
    results: Sequence[QueryResult], k: int
) -> dict[str, dict[str, Any]]:
    categories: dict[str, list[QueryResult]] = {}
    for result in results:
        categories.setdefault(result.category or "Uncategorised", []).append(result)
    return {
        category: _metrics_for(group, k)
        for category, group in sorted(categories.items())
    }


def run_evaluation(
    faqs: Sequence[Mapping] | None = None,
    queries: Sequence[Mapping] | None = None,
    *,
    algorithms: Sequence[str] = EVALUATED_ALGORITHMS,
    top_k: int | None = None,
    engine: ChatbotEngine | None = None,
    thresholds: Mapping[str, float] | None = None,
    persist: bool = True,
    output_path: str | Path | None = None,
    warm_up: bool = True,
) -> EvaluationReport:
    """Evaluate every requested algorithm over the paraphrased query set.

    With ``warm_up=True`` one uncounted retrieval runs before each algorithm's
    timed loop, so the ~6 s first-inference cost of the embedding model does not
    distort the latency statistics (accuracy metrics are unaffected).
    """
    faq_records = list(faqs) if faqs is not None else load_faqs()
    query_records = list(queries) if queries is not None else load_test_queries(faqs=faq_records)

    unknown = [name for name in algorithms if name not in EVALUATED_ALGORITHMS]
    if unknown:
        raise ValueError(f"Unknown algorithms for evaluation: {unknown}")
    k = int(top_k or settings.top_k)

    if engine is None:
        engine = ChatbotEngine(
            faq_records,
            top_k=k,
            thresholds=thresholds,
            log_conversations=False,  # evaluation must not pollute the chat log
            use_semantic_cache=True,
        )

    reports: dict[str, AlgorithmReport] = {}
    for algorithm in algorithms:
        if warm_up and query_records:
            try:
                if algorithm == AUTO_MODE:
                    engine.ask(str(query_records[0]["query"]), algorithm=AUTO_MODE)
                else:
                    engine.retrieve(str(query_records[0]["query"]), algorithm)
            except Exception as exc:  # a warm-up must never break evaluation
                log.warning("Warm-up failed for %s: %s", algorithm, exc)

        results = _evaluate_algorithm(engine, query_records, algorithm)
        metrics = _metrics_for(results, k)
        reports[algorithm] = AlgorithmReport(
            algorithm=algorithm,
            label=ALGORITHM_LABELS.get(algorithm, algorithm),
            metrics=metrics,
            per_category=_per_category(results, k),
            results=results,
        )
        log.info(
            "%s: top1=%.3f top%d=%.3f mrr=%.3f fallback=%.3f",
            algorithm,
            metrics["top1_accuracy"],
            k,
            metrics[f"top{k}_accuracy"],
            metrics["mrr"],
            metrics["fallback_rate"],
        )

    comparison = sorted(
        (
            {
                "algorithm": report.algorithm,
                "label": report.label,
                "top1_accuracy": report.metrics["top1_accuracy"],
                f"top{k}_accuracy": report.metrics[f"top{k}_accuracy"],
                "mrr": report.metrics["mrr"],
                f"precision_at_{k}": report.metrics[f"precision_at_{k}"],
                f"recall_at_{k}": report.metrics[f"recall_at_{k}"],
                "fallback_rate": report.metrics["fallback_rate"],
                "mean_latency_ms": report.metrics["latency"]["mean_ms"],
                "p95_latency_ms": report.metrics["latency"]["p95_ms"],
            }
            for report in reports.values()
        ),
        key=lambda row: (-row["top1_accuracy"], -row["mrr"]),
    )

    dataset = {
        "faqs": len(faq_records),
        "queries": len(query_records),
        "categories": len({str(q.get("category", "")) for q in query_records}),
        "top_k": k,
        "warm_up": warm_up,
    }
    report = EvaluationReport(
        generated_at=utc_timestamp(),
        top_k=k,
        dataset=dataset,
        thresholds={name: round(float(engine.thresholds[name]), 4) for name in engine.thresholds},
        algorithms=reports,
        comparison=comparison,
    )
    if persist:
        report.save(output_path)
    return report


def _print_summary(report: EvaluationReport) -> None:
    k = report.top_k
    print(f"Evaluation over {report.dataset['queries']} queries, {report.dataset['faqs']} FAQs, top_k={k}")
    header = f"{'algorithm':<10}{'top1':>7}{'top' + str(k):>7}{'MRR':>8}{'P@' + str(k):>7}{'R@' + str(k):>7}{'fallback':>10}{'mean ms':>10}"
    print(header)
    print("-" * len(header))
    for row in report.comparison:
        print(
            f"{row['algorithm']:<10}"
            f"{row['top1_accuracy']:>7.3f}"
            f"{row[f'top{k}_accuracy']:>7.3f}"
            f"{row['mrr']:>8.3f}"
            f"{row[f'precision_at_{k}']:>7.3f}"
            f"{row[f'recall_at_{k}']:>7.3f}"
            f"{row['fallback_rate']:>10.3f}"
            f"{row['mean_latency_ms']:>10.2f}"
        )
    print()
    for name, algorithm in report.algorithms.items():
        misses = len(algorithm.misses)
        print(f"{name}: {len(algorithm.results) - misses}/{len(algorithm.results)} top-1 correct, {misses} miss(es)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate FAQ retrieval algorithms.")
    parser.add_argument("--top-k", type=int, default=None, help="Results per algorithm (default: settings.top_k)")
    parser.add_argument("--output", type=str, default=None, help="Where to write the JSON report")
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=list(EVALUATED_ALGORITHMS),
        help=f"Subset of {list(EVALUATED_ALGORITHMS)}",
    )
    args = parser.parse_args(argv)

    report = run_evaluation(
        top_k=args.top_k,
        algorithms=tuple(args.algorithms),
        output_path=args.output,
    )
    _print_summary(report)
    print(f"\nSaved to {Path(args.output) if args.output else settings.evaluation_results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
