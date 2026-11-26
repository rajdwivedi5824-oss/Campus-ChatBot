"""Shared, cached Streamlit services.

Multipage apps cannot import ``app.py`` (that would execute the chat page), so
the cached engine and dataset metadata live here and every page imports them.
One engine per ``top_k`` value is kept for the whole server process, which is
what makes the embedding model load only once.
"""

from __future__ import annotations

import streamlit as st

from algorithms.semantic_search import is_model_available
from core.chatbot_engine import ChatbotEngine
from core.faq_store import load_faqs


@st.cache_resource(show_spinner=False)
def get_engine(top_k: int | None = None) -> ChatbotEngine:
    """Return the process-wide chatbot engine (built lazily, cached)."""
    return ChatbotEngine(top_k=top_k) if top_k else ChatbotEngine()


@st.cache_data(show_spinner=False)
def get_dataset_summary() -> dict[str, int]:
    """FAQ and category counts for headers and sidebars."""
    faqs = load_faqs()
    return {
        "faqs": len(faqs),
        "categories": len({str(faq.get("category", "")) for faq in faqs}),
    }


@st.cache_data(show_spinner=False)
def semantic_available() -> bool:
    """Whether ``sentence-transformers`` can be imported in this process."""
    return is_model_available()


def reset_caches() -> None:
    """Drop cached engine/data (called after FAQ edits on the admin page)."""
    get_engine.clear()
    get_dataset_summary.clear()
    semantic_available.clear()
