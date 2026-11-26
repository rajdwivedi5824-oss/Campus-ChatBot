"""Retrieval evaluation metrics.

Every function here is pure and deterministic: it takes ids and numbers, and
returns a number. No retrieval code, no file system, no Streamlit - that keeps
the metric definitions testable against hand-checked examples, which is what
the evaluation chapter needs.

Conventions
-----------
* ``retrieved`` is a ranked list of FAQ ids, best first (length ``top_k``).
* ``relevant`` is the set of acceptable FAQ ids for that query. The bundled
  dataset has exactly one per query, but all functions support several.
* Precision@k uses **k as the denominator** (standard IR definition), so
  retrieving one correct FAQ out of the top three scores 1/3, not 1.0.
* Every metric lies in ``[0, 1]``; none of them is a probability.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from utils.helpers import safe_divide

Run = tuple[Sequence[str], Sequence[str]]  # (retrieved ids, relevant ids)


def _id_set(ids: Iterable[str]) -> set[str]:
    return {str(item) for item in ids if item not in (None, "")}


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of the top-k results that are relevant."""
    if k <= 0:
        return 0.0
    top_k = [str(item) for item in list(retrieved)[:k]]
    return safe_divide(len(_id_set(top_k) & _id_set(relevant)), k)


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of the relevant ids that appear in the top-k results."""
    relevant_set = _id_set(relevant)
    if not relevant_set or k <= 0:
        return 0.0
    hits = _id_set(list(retrieved)[:k]) & relevant_set
    return safe_divide(len(hits), len(relevant_set))


def hit_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> bool:
    """Whether at least one relevant id is in the top-k results."""
    return len(_id_set(list(retrieved)[:k]) & _id_set(relevant)) > 0


def reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    """``1 / rank`` of the first relevant result, or 0.0 when absent."""
    relevant_set = _id_set(relevant)
    if not relevant_set:
        return 0.0
    for rank, faq_id in enumerate(retrieved, start=1):
        if str(faq_id) in relevant_set:
            return 1.0 / rank
    return 0.0


def top1_accuracy(runs: Iterable[Run]) -> float:
    """Share of queries whose first result is relevant."""
    runs = list(runs)
    if not runs:
        return 0.0
    hits = sum(1 for retrieved, relevant in runs if hit_at_k(retrieved, relevant, 1))
    return safe_divide(hits, len(runs))


def top_k_accuracy(runs: Iterable[Run], k: int = 3) -> float:
    """Share of queries with a relevant result anywhere in the top k."""
    runs = list(runs)
    if not runs:
        return 0.0
    hits = sum(1 for retrieved, relevant in runs if hit_at_k(retrieved, relevant, k))
    return safe_divide(hits, len(runs))


def mean_reciprocal_rank(runs: Iterable[Run]) -> float:
    """Mean of :func:`reciprocal_rank` across queries (MRR)."""
    runs = list(runs)
    if not runs:
        return 0.0
    return sum(reciprocal_rank(retrieved, relevant) for retrieved, relevant in runs) / len(runs)


def mean_precision_at_k(runs: Iterable[Run], k: int = 3) -> float:
    runs = list(runs)
    if not runs:
        return 0.0
    return sum(precision_at_k(r, rel, k) for r, rel in runs) / len(runs)


def mean_recall_at_k(runs: Iterable[Run], k: int = 3) -> float:
    runs = list(runs)
    if not runs:
        return 0.0
    return sum(recall_at_k(r, rel, k) for r, rel in runs) / len(runs)


def fallback_rate(confidences: Iterable[bool]) -> float:
    """Share of queries where no algorithm result cleared the threshold."""
    flags = list(confidences)
    if not flags:
        return 0.0
    return safe_divide(sum(1 for flag in flags if not flag), len(flags))


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolation percentile (``p`` in ``[0, 100]``); 0.0 if empty."""
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (max(0.0, min(100.0, p)) / 100.0)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def latency_stats(values: Sequence[float]) -> dict[str, float]:
    """Mean/median/p95/max of a latency series in milliseconds."""
    if not values:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(float(value) for value in values)
    return {
        "mean_ms": round(sum(ordered) / len(ordered), 3),
        "median_ms": round(percentile(ordered, 50), 3),
        "p95_ms": round(percentile(ordered, 95), 3),
        "max_ms": round(max(ordered), 3),
    }


def summarize(
    runs: Sequence[Run],
    confidences: Sequence[bool],
    k: int = 3,
    latencies: Sequence[float] | None = None,
) -> dict[str, float | int | dict[str, float]]:
    """Bundle every metric for one algorithm into a JSON-friendly dict."""
    return {
        "total_queries": len(runs),
        "answered": sum(1 for flag in confidences if flag),
        "top1_accuracy": round(top1_accuracy(runs), 4),
        f"top{k}_accuracy": round(top_k_accuracy(runs, k), 4),
        "mrr": round(mean_reciprocal_rank(runs), 4),
        f"precision_at_{k}": round(mean_precision_at_k(runs, k), 4),
        f"recall_at_{k}": round(mean_recall_at_k(runs, k), 4),
        "fallback_rate": round(fallback_rate(confidences), 4),
        "latency": latency_stats(latencies or []),
    }
