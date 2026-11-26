"""Conversation analytics - what students actually asked.

Reads the two logs the chat engine writes:

* ``data/conversations.csv`` - answered questions (one row per answer)
* ``data/unanswered_queries.csv`` - questions where nothing cleared threshold

Both are plain CSV so they can be opened in Excel or analysed here. This page
never calls a retriever; it only reads files, so it stays fast and safe.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.config import CHART_COLORS, settings
from utils.ui import (
    apply_chart_theme,
    inject_theme,
    render_back_to_site,
    render_footer,
    render_header,
)

ANALYTICS_COLUMNS_CONVERSATIONS = (
    "timestamp",
    "query",
    "resolved_algorithm",
    "faq_id",
    "category",
    "score",
    "response_time_ms",
    "attempts_summary",
)


def load_log(path: Path) -> pd.DataFrame:
    """Read a log CSV defensively: missing, empty or malformed files are empty."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return pd.DataFrame()
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def formatted_times(frame: pd.DataFrame) -> pd.Series:
    if "timestamp" not in frame.columns:
        return pd.Series(dtype="object")
    parsed = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
    return parsed.dt.strftime("%d %b %Y, %H:%M").fillna("")


def render_sidebar(conversations: pd.DataFrame, unanswered: pd.DataFrame) -> None:
    with st.sidebar:
        st.markdown("### Logs")
        st.caption("Both files are written by the chat engine on this machine.")
        for path, frame in (
            (settings.conversations_path, conversations),
            (settings.unanswered_path, unanswered),
        ):
            exists = "exists" if path.exists() else "not created yet"
            st.markdown(f"- `{path.name}` · {len(frame)} row(s) · {exists}")
        st.divider()
        st.caption(
            "A row is written for every answered question, and a row is written to "
            "the unanswered log whenever no algorithm clears its threshold."
        )
        st.divider()
        if st.button("Refresh data", width="stretch"):
            st.rerun()

        render_back_to_site()


def metric_row(conversations: pd.DataFrame, unanswered: pd.DataFrame) -> None:
    answered = len(conversations)
    missed = len(unanswered)
    total = answered + missed
    fallback_share = (missed / total) if total else 0.0
    response = numeric(conversations, "response_time_ms").dropna()

    columns = st.columns(4)
    columns[0].metric("Answered questions", f"{answered:,}")
    columns[1].metric("Unanswered questions", f"{missed:,}")
    columns[2].metric("Fallback share", f"{fallback_share:.1%}")
    columns[3].metric(
        "Median response",
        f"{response.median():.0f} ms" if not response.empty else "n/a",
    )
    if not response.empty:
        st.caption(
            f"Response time: mean {response.mean():.0f} ms · "
            f"p95 {response.quantile(0.95):.0f} ms · max {response.max():.0f} ms "
            "(includes the first-answer model load)."
        )


def algorithm_mix_chart(conversations: pd.DataFrame) -> None:
    if "resolved_algorithm" not in conversations.columns:
        st.info("No answered conversations yet.")
        return
    counts = conversations["resolved_algorithm"].fillna("unknown").value_counts()
    figure = go.Figure(
        go.Bar(
            x=counts.index.tolist(),
            y=counts.values.tolist(),
            marker_color=[CHART_COLORS[i % len(CHART_COLORS)] for i in range(len(counts))],
            text=counts.values.tolist(),
            textposition="outside",
        )
    )
    figure.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        yaxis=dict(title="answers"),
        xaxis=dict(title="algorithm that answered"),
    )
    st.plotly_chart(apply_chart_theme(figure), width="stretch")


def category_chart(conversations: pd.DataFrame) -> None:
    if "category" not in conversations.columns:
        st.info("No answered conversations yet.")
        return
    counts = conversations["category"].fillna("Uncategorised").value_counts()
    counts = counts.sort_values()
    figure = go.Figure(
        go.Bar(
            x=counts.values.tolist(),
            y=counts.index.tolist(),
            orientation="h",
            marker_color=CHART_COLORS[0],
            text=counts.values.tolist(),
            textposition="outside",
        )
    )
    figure.update_layout(
        height=340,
        margin=dict(l=10, r=30, t=20, b=10),
        xaxis=dict(title="questions answered"),
    )
    st.plotly_chart(apply_chart_theme(figure), width="stretch")


def latency_chart(conversations: pd.DataFrame) -> None:
    values = numeric(conversations, "response_time_ms").dropna()
    if values.empty:
        st.info("No response-time data yet.")
        return
    figure = go.Figure(
        go.Histogram(
            x=values,
            nbinsx=30,
            marker_color=CHART_COLORS[1],
        )
    )
    figure.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(title="response time (ms)"),
        yaxis=dict(title="questions"),
    )
    st.plotly_chart(apply_chart_theme(figure), width="stretch")
    st.caption(
        "Long tails are usually the first question after a restart, which pays "
        "the embedding-model load; steady-state semantic answers are ~10-15 ms."
    )


def top_unanswered(unanswered: pd.DataFrame) -> None:
    if unanswered.empty:
        st.success("No unanswered questions logged yet.")
        return
    frame = unanswered.copy()
    frame["count"] = 1
    grouped = (
        frame.groupby("query", dropna=False)
        .agg(
            times_asked=("count", "sum"),
            best_score=("best_score", "max"),
            best_faq_id=("best_faq_id", "first"),
            best_algorithm=("best_algorithm", "first"),
        )
        .reset_index()
        .sort_values(["times_asked", "best_score"], ascending=[False, False])
        .head(20)
    )
    grouped["best_score"] = pd.to_numeric(grouped["best_score"], errors="coerce")
    st.dataframe(
        [
            {
                "question": row["query"],
                "times asked": int(row["times_asked"]),
                "closest FAQ": row["best_faq_id"] if isinstance(row["best_faq_id"], str) else "",
                "best score": (
                    round(row["best_score"], 3)
                    if pd.notna(row["best_score"])
                    else None
                ),
                "algorithm": row["best_algorithm"] if isinstance(row["best_algorithm"], str) else "",
            }
            for _, row in grouped.iterrows()
        ],
        hide_index=True,
    )
    st.caption(
        "Use this list to add or reword FAQs: a repeated question with a high "
        "best score usually means the threshold is slightly too strict, while a "
        "low score usually means the FAQ is missing."
    )


def recent_conversations(conversations: pd.DataFrame) -> None:
    if conversations.empty:
        return
    columns = [column for column in ANALYTICS_COLUMNS_CONVERSATIONS if column in conversations.columns]
    frame = conversations.tail(20).iloc[::-1]
    display = frame[columns].copy()
    if "timestamp" in display.columns:
        display["timestamp"] = formatted_times(frame).values
    if "score" in display.columns:
        display["score"] = pd.to_numeric(display["score"], errors="coerce").round(3)
    if "query_id" in frame.columns:
        display["query id"] = frame["query_id"].values
    st.dataframe(display, hide_index=True)
    st.caption("Most recent 20 answered questions, newest first.")


def download_buttons(conversations: pd.DataFrame, unanswered: pd.DataFrame) -> None:
    columns = st.columns(2)
    if not conversations.empty:
        columns[0].download_button(
            "Download conversations.csv",
            data=conversations.to_csv(index=False).encode("utf-8"),
            file_name="conversations.csv",
            mime="text/csv",
        )
    if not unanswered.empty:
        columns[1].download_button(
            "Download unanswered_queries.csv",
            data=unanswered.to_csv(index=False).encode("utf-8"),
            file_name="unanswered_queries.csv",
            mime="text/csv",
        )
    st.caption("Exports contain exactly what is on disk, including any extra columns.")


def main() -> None:
    st.set_page_config(
        page_title="Analytics · Campus Service Chatbot",
        page_icon=":material/insights:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    conversations = load_log(settings.conversations_path)
    unanswered = load_log(settings.unanswered_path)
    render_sidebar(conversations, unanswered)

    render_header(
        "Conversation Analytics",
        "What students asked, which algorithm answered, and which questions the "
        "FAQ dataset could not handle.",
        chips=(
            f"{len(conversations)} answered",
            f"{len(unanswered)} unanswered",
            "local CSV logs",
        ),
        eyebrow="Usage insights",
    )

    if conversations.empty and unanswered.empty:
        st.info(
            "No conversation logs yet. Ask a question on the chat page and rows "
            "will appear here automatically."
        )
        st.caption(
            f"Expected files: `{settings.conversations_path.name}` and "
            f"`{settings.unanswered_path.name}` in the data folder."
        )
        render_footer()
        return

    st.markdown("### Overview")
    metric_row(conversations, unanswered)

    st.markdown("### Answered questions by algorithm and category")
    left, right = st.columns(2)
    with left:
        algorithm_mix_chart(conversations)
    with right:
        category_chart(conversations)

    st.markdown("### Response times")
    latency_chart(conversations)

    st.markdown("### Most frequent unanswered questions")
    top_unanswered(unanswered)

    st.markdown("### Recent conversations")
    recent_conversations(conversations)

    st.markdown("### Export")
    download_buttons(conversations, unanswered)

    render_footer()


main()
