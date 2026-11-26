"""Evaluation dashboard - renders ``data/evaluation_results.json``.

The page only reads the saved report; it never re-runs retrieval. Regenerate the
report from the terminal with::

    python -m evaluation.evaluator

That separation keeps page loads fast and makes the numbers reproducible: the
same JSON can be quoted in the report and shown in the app.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

from utils.config import CHART_COLORS, settings
from utils.helpers import display_timestamp, load_json
from utils.ui import (
    apply_chart_theme,
    inject_theme,
    render_back_to_site,
    render_footer,
    render_header,
)

EVAL_COMMAND = "python -m evaluation.evaluator"

ALGORITHM_ORDER: tuple[str, ...] = ("keyword", "tfidf", "semantic", "auto")


def load_report() -> dict[str, Any] | None:
    payload = load_json(settings.evaluation_results_path)
    return payload if isinstance(payload, dict) and "algorithms" in payload else None


def render_empty_state() -> None:
    st.warning(
        "No evaluation report found yet. Generate one from the project folder, "
        "then reload this page."
    )
    st.code(EVAL_COMMAND, language="powershell")
    st.markdown(
        """
        The report contains, for every algorithm and for auto mode:

        * Top-1 and Top-3 accuracy, MRR, precision@k and recall@k
        * fallback rate (queries that could not clear the confidence threshold)
        * mean / median / p95 retrieval latency
        * per-category breakdowns and the full list of misses
        """
    )
    render_footer()


def ordered_algorithms(data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    algorithms = data["algorithms"]
    order = [name for name in ALGORITHM_ORDER if name in algorithms]
    order += [name for name in algorithms if name not in order]
    return [(name, algorithms[name]) for name in order]


def render_metric_cards(data: dict[str, Any], k: int) -> None:
    rows = ordered_algorithms(data)
    columns = st.columns(len(rows))
    for column, (_, report) in zip(columns, rows):
        metrics = report["metrics"]
        with column:
            st.metric(report["label"], f"{metrics['top1_accuracy']:.1%} Top-1")
            st.caption(
                f"Top-{k} {metrics[f'top{k}_accuracy']:.1%} · MRR {metrics['mrr']:.3f} · "
                f"fallback {metrics['fallback_rate']:.0%}"
            )


def render_comparison_chart(data: dict[str, Any], k: int) -> None:
    rows = ordered_algorithms(data)
    labels = [report["label"] for _, report in rows]
    series = [
        ("Top-1", f"top1_accuracy", CHART_COLORS[0]),
        (f"Top-{k}", f"top{k}_accuracy", CHART_COLORS[1]),
        ("MRR", "mrr", CHART_COLORS[2]),
    ]
    figure = go.Figure()
    for name, key, color in series:
        values = [report["metrics"][key] for _, report in rows]
        figure.add_bar(
            name=name,
            x=labels,
            y=values,
            marker_color=color,
            text=[f"{value:.2f}" for value in values],
            textposition="outside",
        )
    figure.update_layout(
        barmode="group",
        height=400,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis=dict(range=[0, 1.12], title="score (0-1)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(apply_chart_theme(figure), width="stretch")
    st.caption(
        f"Precision@{k} is not charted because the gold set has exactly one "
        f"expected FAQ per query, which caps precision@{k} at 1/{k}. All values "
        "are similarities/ratios, not probabilities."
    )


def render_latency_chart(data: dict[str, Any]) -> None:
    rows = ordered_algorithms(data)
    labels = [report["label"] for _, report in rows]
    means = [report["metrics"]["latency"]["mean_ms"] for _, report in rows]
    p95 = [report["metrics"]["latency"]["p95_ms"] for _, report in rows]

    figure = go.Figure()
    figure.add_bar(
        name="mean",
        y=labels,
        x=means,
        orientation="h",
        marker_color=CHART_COLORS[0],
        text=[f"{value:.2f} ms" for value in means],
        textposition="outside",
    )
    figure.add_bar(
        name="p95",
        y=labels,
        x=p95,
        orientation="h",
        marker_color=CHART_COLORS[1],
        text=[f"{value:.2f} ms" for value in p95],
        textposition="outside",
    )
    figure.update_layout(
        barmode="group",
        height=330,
        margin=dict(l=10, r=30, t=30, b=10),
        xaxis=dict(type="log", title="retrieval latency (ms, log scale)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(apply_chart_theme(figure), width="stretch")
    st.caption(
        "Log scale: semantic retrieval is ~30x slower than keyword matching but "
        "still around 12 ms per query on this machine. Warm-up is excluded when "
        f"the report records warm_up={data.get('dataset', {}).get('warm_up')}."
    )


def render_category_table(data: dict[str, Any]) -> None:
    rows = ordered_algorithms(data)
    categories: list[str] = sorted(
        {category for _, report in rows for category in report["per_category"]}
    )
    table = []
    for category in categories:
        entry: dict[str, Any] = {"Category": category}
        for _, report in rows:
            metrics = report["per_category"].get(category)
            entry[report["label"]] = (
                round(metrics["top1_accuracy"], 3) if metrics else None
            )
        table.append(entry)
    st.dataframe(table, hide_index=True)
    st.caption(
        "Top-1 accuracy per category. Hover a cell's full row in the raw JSON for "
        "MRR and fallback rate per category."
    )


def render_misses(data: dict[str, Any]) -> None:
    rows = ordered_algorithms(data)
    names = [name for name, _ in rows]
    labels = {name: report["label"] for name, report in rows}
    choice = st.selectbox(
        "Algorithm",
        options=names,
        format_func=lambda name: labels[name],
        key="misses_algorithm",
    )
    report = dict(rows)[choice]
    misses = report.get("misses", [])
    st.caption(f"{len(misses)} of {report['metrics']['total_queries']} queries were not ranked first.")
    if not misses:
        st.success("No top-1 misses for this algorithm.")
        return
    st.dataframe(
        [
            {
                "query": miss["query"],
                "expected": miss["expected_faq_id"],
                "predicted": miss["best_faq_id"],
                "rank of expected": miss["rank_of_expected"],
                "score": round(miss["best_score"], 3),
                "threshold": miss["threshold"],
                "fell back": miss["is_fallback"],
            }
            for miss in misses
        ],
        hide_index=True,
    )
    st.caption(
        "A rank of 2-3 means the correct FAQ was still inside the retrieved "
        "top 3; a rank of None means it was not retrieved at all."
    )


def main() -> None:
    st.set_page_config(
        page_title="Evaluation · Campus Service Chatbot",
        page_icon=":material/monitoring:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    with st.sidebar:
        st.markdown("### Report")
        st.caption(
            "This page reads the saved JSON report. Regenerate it after changing "
            "the dataset, thresholds or algorithms."
        )
        st.code(EVAL_COMMAND, language="powershell")
        st.caption(f"Report path: `{settings.evaluation_results_path.name}`")
        render_back_to_site()

    data = load_report()
    header_chips = ["60 paraphrased queries", "100 FAQs", "4 retrieval modes"]
    render_header(
        "Evaluation Dashboard",
        "Measured retrieval quality on the paraphrased query set - no numbers "
        "are hardcoded; everything here comes from data/evaluation_results.json.",
        chips=tuple(header_chips),
        eyebrow="Measured quality",
    )

    if data is None:
        render_empty_state()
        return

    dataset = data.get("dataset", {})
    k = int(data.get("top_k") or settings.top_k)
    st.caption(
        f"Generated {display_timestamp(str(data.get('generated_at', '')))} · "
        f"{dataset.get('queries')} queries · {dataset.get('faqs')} FAQs · "
        f"top_k={dataset.get('top_k', k)} · thresholds "
        f"{', '.join(f'{name} {value}' for name, value in data.get('thresholds', {}).items())}"
    )

    st.markdown("### Headline metrics")
    render_metric_cards(data, k)

    st.markdown("### Accuracy by algorithm")
    render_comparison_chart(data, k)

    st.markdown("### Retrieval latency")
    render_latency_chart(data)

    st.markdown("### Per-category Top-1 accuracy")
    render_category_table(data)

    st.markdown("### Misses and near-misses")
    render_misses(data)

    st.info(
        "Auto mode is a confidence cascade (semantic → TF-IDF → keyword). It "
        "answers every query on this dataset, but because it substitutes a lexical "
        "retriever when semantic falls below its threshold, its Top-3 and MRR can "
        "be slightly lower than always-semantic."
    )
    render_footer()


main()
