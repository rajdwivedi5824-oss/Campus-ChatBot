"""Algorithm Comparison page - one question, three retrievers, side by side.

Scores are shown next to each algorithm's own threshold because the three
scores are **not on the same scale**: keyword overlap, TF-IDF cosine and
embedding cosine cannot be compared numerically. What is comparable is the
decision each algorithm would make: answer, or fall back.

Run with ``streamlit run app.py`` and open "Algorithm Comparison" in the sidebar.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from core.chatbot_engine import ALGORITHM_LABELS, ALGORITHMS, ChatbotEngine
from utils.config import settings
from utils.services import get_dataset_summary, get_engine
from utils.ui import (
    inject_theme,
    render_back_to_site,
    render_badge,
    render_demo_notice,
    render_footer,
    render_header,
)

EXAMPLES: tuple[str, ...] = (
    "When does the library shut at night?",
    "My fee was debited but the portal shows unpaid",
    "I was marked absent even though I attended",
)

ORDER: tuple[str, ...] = ("keyword", "tfidf", "semantic")


def queue_example(example: str) -> None:
    st.session_state["comparison_query"] = example


def render_sidebar() -> int:
    with st.sidebar:
        st.markdown("### Comparison settings")
        top_k = st.slider(
            "Results per algorithm",
            min_value=1,
            max_value=5,
            value=int(settings.top_k),
        )
        st.caption(
            "Each algorithm applies its own confidence threshold. Scores across "
            "algorithms are not directly comparable."
        )
        st.divider()
        st.markdown("### Thresholds in use")
        for key in ORDER:
            st.markdown(f"- **{ALGORITHM_LABELS[key]}**: {settings.threshold_for(key):.2f}")
        st.divider()
        stats = get_dataset_summary()
        st.caption(f"Comparing over {stats['faqs']} FAQs in {stats['categories']} categories.")

        render_back_to_site()
    return top_k


def algorithm_card(column: Any, algorithm: str, result: Any) -> None:
    """Render one algorithm's best result and its ranked list."""
    with column:
        with st.container(border=True, key=f"algo-card-{algorithm}"):
            st.markdown(f"#### {ALGORITHM_LABELS[algorithm]}")
            best = result.best

            if best is None:
                st.warning("No candidates returned for this question.")
                return

            st.metric("Best similarity score", f"{best.score:.3f}")
            st.progress(
                min(1.0, max(0.0, best.score)),
                text=f"threshold {result.threshold:.2f}",
            )

            if result.is_confident:
                render_badge("Would answer", "ok")
            else:
                render_badge("Would fall back", "warn")

            st.markdown(f"**{best.faq_id} — {best.question}**")
            st.caption(best.category)

            if best.matched_terms:
                st.caption("Shared query words: " + ", ".join(best.matched_terms))
            else:
                st.caption("No shared query words — decided by meaning alone.")

            st.caption(
                f"{len(result.matches)} ranked result(s) · "
                f"{result.retrieval_time_ms:.1f} ms"
            )

            with st.expander("Ranked results", expanded=False):
                st.dataframe(
                    [
                        {
                            "rank": match.rank,
                            "faq": match.faq_id,
                            "question": match.question,
                            "score": round(match.score, 4),
                        }
                        for match in result.matches
                    ],
                    hide_index=True,
                )
                st.caption(f"Answer preview: {best.answer}")


def render_agreement(results: dict[str, Any]) -> None:
    """Summarise whether the algorithms actually chose the same FAQ."""
    best_ids = {name: (result.best.faq_id if result.best else None) for name, result in results.items()}
    confident = {
        name: best_ids[name]
        for name, result in results.items()
        if result.is_confident and best_ids[name]
    }
    unique_all = {faq_id for faq_id in best_ids.values() if faq_id}

    st.markdown("### Agreement")
    if len(unique_all) <= 1 and unique_all:
        st.success(
            f"All three algorithms selected the same FAQ: **{unique_all.pop()}**. "
            "This is the strongest possible agreement signal."
        )
    elif not unique_all:
        st.error("No algorithm returned a candidate.")
    else:
        st.warning(
            f"The algorithms picked {len(unique_all)} different FAQs. "
            "Lexical retrievers match wording; the semantic model matches meaning."
        )

    summary_rows = []
    for name in ORDER:
        result = results[name]
        summary_rows.append(
            {
                "algorithm": ALGORITHM_LABELS[name],
                "top_faq": best_ids[name] or "-",
                "score": round(result.best_score, 4),
                "threshold": round(result.threshold, 3),
                "decision": "answer" if result.is_confident else "fall back",
                "retrieval_ms": round(result.retrieval_time_ms, 2),
            }
        )
    st.dataframe(summary_rows, hide_index=True)

    st.caption(
        "Auto mode in the chat page walks semantic → TF-IDF → keyword and stops "
        "at the first 'answer' decision above."
    )


def main() -> None:
    st.set_page_config(
        page_title="Algorithm Comparison · Campus Service Chatbot",
        page_icon=":material/balance:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    top_k = render_sidebar()
    engine: ChatbotEngine = get_engine(top_k)

    render_header(
        "Algorithm Comparison",
        "Ask one question and see how keyword matching, TF-IDF and sentence "
        "embeddings each rank the FAQ dataset.",
        chips=("Same 100 FAQs", "Same thresholds", "Different retrieval logic"),
        eyebrow="Retrieval comparison",
    )
    render_demo_notice()

    columns = st.columns(len(EXAMPLES))
    for column, example in zip(columns, EXAMPLES):
        column.button(
            example,
            key=f"cmp_example_{example}",
            width="stretch",
            on_click=queue_example,
            args=(example,),
        )

    query = st.text_input(
        "Question to compare",
        key="comparison_query",
        placeholder="e.g. When does the library shut at night?",
    )
    compare = st.button("Compare algorithms", type="primary")

    if not compare:
        st.info("Type a question (or pick an example) and press Compare.")
        render_footer()
        return

    text = (query or "").strip()
    if not text:
        st.warning("Please enter a question first.")
        render_footer()
        return

    results: dict[str, Any] = {}
    with st.spinner("Running all three retrievers..."):
        for name in ORDER:
            results[name] = engine.retrieve(text, name)

    st.markdown("### Side-by-side results")
    result_columns = st.columns(3)
    for column, name in zip(result_columns, ORDER):
        algorithm_card(column, name, results[name])

    render_agreement(results)
    render_footer()


main()
