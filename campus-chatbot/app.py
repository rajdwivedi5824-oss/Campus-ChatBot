"""Campus Service Chatbot - main Streamlit application (Phase 7).

Run with::

    streamlit run app.py

One cached :class:`ChatbotEngine` serves the whole process, so the MiniLM model
and the FAQ indexes are built once instead of on every interaction.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from core.chatbot_engine import ALGORITHM_LABELS, AUTO_MODE, ChatbotEngine
from utils.config import ALGORITHMS, settings
from utils.logger import get_logger
from utils.services import get_dataset_summary, get_engine, semantic_available
from utils.ui import (
    inject_theme,
    render_answer_card,
    render_answer_meta,
    render_back_to_site,
    render_badge,
    render_demo_notice,
    render_fallback_card,
    render_footer,
    render_header,
    render_match_details,
    render_section_head,
    render_service_grid,
)

log = get_logger(__name__)

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "When does the library shut at night?",
    "How do I replace a lost student ID card?",
    "When is the semester fee payment deadline?",
)

ALGORITHM_OPTIONS: tuple[str, ...] = ("auto", *ALGORITHMS)

# The six quick-start services. Each card submits a real question through the
# same ChatbotEngine as the chat input - the queries mirror FAQ entries so the
# retrieval, thresholds and no-match handling all behave exactly as usual.
SERVICES: tuple[dict[str, str], ...] = (
    {
        "key": "hostel",
        "title": "Hostel & Mess",
        "description": "Warden contacts, mess timings, room and Wi-Fi complaints.",
        "cta": "Ask about hostel",
        "query": "How do I report a broken fan or light in my hostel room?",
        "icon": (
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M3 21V8.5L12 3l9 5.5V21"/><path d="M9 21v-6h6v6"/>'
            '<path d="M9 11h.01M15 11h.01"/></svg>'
        ),
    },
    {
        "key": "library",
        "title": "Library",
        "description": "Opening hours, borrowing limits, renewals and study rooms.",
        "cta": "Ask about library",
        "query": "What are the library closing hours?",
        "icon": (
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>'
            '<path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2Z"/>'
            '<path d="M8 7h8M8 11h6"/></svg>'
        ),
    },
    {
        "key": "fees",
        "title": "Fees & Finance",
        "description": "Payment deadlines, installments, receipts and refunds.",
        "cta": "Ask about fees",
        "query": "When is the semester fee payment deadline?",
        "icon": (
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
            '<rect x="2" y="5" width="20" height="14" rx="3"/>'
            '<path d="M2 10h20M6 15h4"/></svg>'
        ),
    },
    {
        "key": "student-id",
        "title": "Student ID",
        "description": "New cards, replacements, door access and name updates.",
        "cta": "Ask about ID cards",
        "query": "I lost my student ID card. How do I get a replacement?",
        "icon": (
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
            '<rect x="2" y="4" width="20" height="16" rx="3"/>'
            '<circle cx="8.5" cy="10.5" r="2"/><path d="M5.5 16c.8-1.4 2-2 3-2s2.2.6 3 2"/>'
            '<path d="M15 10h4M15 14h4"/></svg>'
        ),
    },
    {
        "key": "transport",
        "title": "Transport",
        "description": "Bus routes, passes, pickup points and shuttle services.",
        "cta": "Ask about transport",
        "query": "Where can I find the university bus routes and timings?",
        "icon": (
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
            '<rect x="3" y="4" width="18" height="13" rx="3"/>'
            '<path d="M3 11h18M7 20v-3M17 20v-3"/>'
            '<circle cx="7.5" cy="14" r=".6"/><circle cx="16.5" cy="14" r=".6"/></svg>'
        ),
    },
    {
        "key": "examinations",
        "title": "Examinations",
        "description": "Timetables, hall tickets, results and revaluation.",
        "cta": "Ask about exams",
        "query": "Where is the examination timetable published?",
        "icon": (
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M14 2H7a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7z"/>'
            '<path d="M14 2v5h5M9 14l2 2 4-4"/></svg>'
        ),
    },
)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def render_sidebar() -> tuple[str, int]:
    """Draw the settings sidebar and return the chosen algorithm and top-k."""
    labels = {key: ALGORITHM_LABELS[key] for key in ALGORITHM_OPTIONS}
    default_key = settings.default_algorithm
    default_index = (
        ALGORITHM_OPTIONS.index(default_key)
        if default_key in ALGORITHM_OPTIONS
        else ALGORITHM_OPTIONS.index(AUTO_MODE)
    )

    with st.sidebar:
        st.markdown("### Settings")
        algorithm = st.selectbox(
            "Retrieval algorithm",
            options=list(ALGORITHM_OPTIONS),
            index=default_index,
            format_func=lambda key: labels[key],
            help=(
                "Automatic tries semantic retrieval first, then TF-IDF, then "
                "keyword matching, and stops at the first confident result."
            ),
        )
        top_k = st.slider(
            "Results to retrieve",
            min_value=1,
            max_value=5,
            value=int(settings.top_k),
            help="How many candidate FAQs are ranked per algorithm.",
        )

        with st.expander("Confidence thresholds", expanded=False):
            st.caption(
                "A result is accepted only if its score reaches the threshold for "
                "that algorithm. Scores are similarities, not probabilities."
            )
            for key in ALGORITHMS:
                st.markdown(
                    f"- **{ALGORITHM_LABELS[key]}**: {settings.threshold_for(key):.2f}"
                )

        st.divider()
        stats = get_dataset_summary()
        st.markdown("### Knowledge base")
        st.markdown(
            f"{stats['faqs']} FAQs across {stats['categories']} service categories."
        )

        if semantic_available():
            render_badge("Semantic model ready", "ok")
        else:
            render_badge("Semantic model unavailable - lexical only", "warn")

        st.divider()
        if st.button("Clear conversation", width="stretch"):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()

        st.caption(
            "First question may take a few seconds while the embedding model and "
            "index load. Later answers are much faster."
        )

        render_back_to_site()

    return algorithm, top_k


# ---------------------------------------------------------------------------
# Message rendering
# ---------------------------------------------------------------------------


def meta_from_answer(answer: Any) -> dict[str, Any]:
    """Turn a ChatAnswer into the dict stored in session state."""
    attempts = list(answer.attempts)
    resolved = answer.resolved_algorithm or ""
    return {
        "is_fallback": answer.is_fallback,
        "faq_id": answer.faq_id,
        "category": answer.category,
        "score": answer.score,
        "algorithm": resolved or answer.requested_algorithm,
        "algorithm_label": ALGORITHM_LABELS.get(resolved or answer.requested_algorithm, ""),
        "threshold": (
            next(
                (a.get("threshold") for a in attempts if a.get("algorithm") == resolved),
                settings.threshold_for(resolved) if resolved in ALGORITHMS else 0.0,
            )
            or 0.0
        ),
        "response_time_ms": answer.response_time_ms,
        "retrieval_time_ms": answer.retrieval_time_ms,
        "matched_question": answer.matched_question,
        "matched_terms": answer.matched_terms,
        "attempts": attempts,
        "timestamp": answer.timestamp,
        "query_id": answer.query_id,
    }


def render_assistant_message(content: str, meta: dict[str, Any]) -> None:
    with st.chat_message("assistant"):
        if meta.get("is_fallback"):
            best = None
            candidates = [a for a in meta.get("attempts", []) if a.get("faq_id")]
            if candidates:
                best = max(candidates, key=lambda attempt: float(attempt.get("score") or 0.0))
            render_fallback_card(content, best)
            if meta.get("attempts"):
                with st.expander("What was tried"):
                    st.dataframe(
                        [
                            {
                                "algorithm": attempt.get("algorithm"),
                                "best score": round(float(attempt.get("score") or 0.0), 4),
                                "threshold": round(float(attempt.get("threshold") or 0.0), 3),
                                "confident": bool(attempt.get("is_confident")),
                            }
                            for attempt in meta["attempts"]
                        ],
                        hide_index=True,
                    )
                    st.caption(
                        "This question was logged to data/unanswered_queries.csv "
                        "so staff can review or add a FAQ for it."
                    )
        else:
            render_answer_card(content)
            render_answer_meta(meta)
            render_match_details(meta)


def render_history() -> None:
    for message in st.session_state.messages:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        else:
            render_assistant_message(message["content"], message.get("meta") or {})


# ---------------------------------------------------------------------------
# Interaction
# ---------------------------------------------------------------------------


def queue_example(example: str) -> None:
    """Button callback: stash the example and let Streamlit rerun normally."""
    st.session_state.pending_prompt = example


def answer_question(prompt: str, engine: ChatbotEngine, algorithm: str) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    try:
        with st.spinner("Searching the FAQ knowledge base..."):
            answer = engine.ask(prompt, algorithm=algorithm)
        meta = meta_from_answer(answer)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer.answer, "meta": meta}
        )
    except Exception as exc:  # never show a raw traceback to a student
        log.exception("Failed to answer %r", prompt)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": (
                    "Something went wrong while searching the FAQ dataset. "
                    "Please try again, or check the terminal log for details."
                ),
                "meta": {"is_fallback": True, "attempts": [], "error": str(exc)},
            }
        )
    st.rerun()


def main() -> None:
    st.set_page_config(
        page_title=settings.app_title,
        page_icon=settings.app_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_prompt", None)

    algorithm, top_k = render_sidebar()
    engine = get_engine(top_k)

    # Handle a queued example question before drawing the transcript, so the
    # answer appears in this run instead of one rerun later.
    pending = st.session_state.pop("pending_prompt", None)
    if pending:
        answer_question(str(pending).strip(), engine, algorithm)

    render_header(
        settings.app_title,
        "Ask about hostel complaints, library hours, fees, ID cards, transport, "
        "examinations, attendance, scholarships or administrative services.",
        chips=(
            "Keyword matching",
            "TF-IDF cosine",
            "MiniLM embeddings",
            f"{get_dataset_summary()['faqs']} FAQs",
        ),
        eyebrow="Semantic FAQ matching",
    )
    render_demo_notice()

    if not st.session_state.messages:
        render_section_head(
            "Popular campus services",
            "Jump straight to the six services students ask about most.",
        )
        render_service_grid(SERVICES, queue_example)

        st.caption("Example questions:")
        columns = st.columns(len(EXAMPLE_QUESTIONS))
        for column, example in zip(columns, EXAMPLE_QUESTIONS):
            column.button(
                example,
                key=f"example_{example}",
                width="stretch",
                on_click=queue_example,
                args=(example,),
            )

    render_history()
    render_footer()

    prompt = st.chat_input("Ask a question about campus services...")
    if prompt:
        answer_question(str(prompt).strip(), engine, algorithm)


main()
