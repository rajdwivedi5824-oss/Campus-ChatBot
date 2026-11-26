"""FAQ management - browse, add, edit, delete and import/export the FAQ dataset.

Every write goes through :mod:`core.faq_admin`, which validates the whole dataset,
copies the previous ``faqs.json`` to a timestamped backup, and only then saves.
After a successful write the cached engine is cleared, so the chat and comparison
pages see the new data immediately (the embedding cache rebuilds on first use).

Run with ``streamlit run app.py`` and open "FAQ Management" in the sidebar.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.faq_admin import (
    FAQAdminError,
    assign_ids,
    faqs_to_csv_bytes,
    load_for_admin,
    parse_faq_csv,
    replace_dataset,
    save_with_backup,
)
from core.faq_store import dataset_summary, get_faq_by_id, next_faq_id
from utils.config import CATEGORIES, settings
from utils.services import reset_caches
from utils.ui import (
    inject_theme,
    render_back_to_site,
    render_demo_notice,
    render_footer,
    render_header,
)


def flash(message: str) -> None:
    st.session_state["admin_flash"] = message


def show_flash() -> None:
    message = st.session_state.pop("admin_flash", None)
    if message:
        st.success(message)


def persist(faqs: list[dict[str, Any]], message: str) -> None:
    """Save with backup, clear cached indexes, then rerun to refresh the UI."""
    try:
        _, backup = save_with_backup(faqs)
    except Exception as exc:  # validation or disk problem
        st.error(f"Could not save the FAQ dataset: {exc}")
        return
    reset_caches()
    suffix = f" Backup: {backup.name}." if backup else ""
    flash(message + suffix)
    st.rerun()


def browse_tab(faqs: list[dict[str, Any]]) -> None:
    st.markdown("#### Browse and search")
    columns = st.columns([2, 1])
    search = columns[0].text_input(
        "Search question, answer or keywords",
        key="browse_search",
        placeholder="e.g. library, scholarship, ID card",
    )
    categories = columns[1].multiselect(
        "Categories", options=list(CATEGORIES), key="browse_categories"
    )

    needle = (search or "").strip().lower()
    filtered = []
    for faq in faqs:
        if categories and faq["category"] not in categories:
            continue
        haystack = " ".join(
            [
                faq["question"],
                faq["answer"],
                " ".join(faq["keywords"]),
                " ".join(faq["paraphrases"]),
            ]
        ).lower()
        if needle and needle not in haystack:
            continue
        filtered.append(faq)

    st.caption(f"Showing {len(filtered)} of {len(faqs)} FAQs.")
    st.dataframe(
        [
            {
                "id": faq["id"],
                "category": faq["category"],
                "question": faq["question"],
                "keywords": ", ".join(faq["keywords"]),
            }
            for faq in filtered
        ],
        hide_index=True,
        height=420,
    )

    with st.expander("Preview full answer"):
        if not filtered:
            st.info("No FAQ matches the current filter.")
        else:
            choice = st.selectbox(
                "FAQ",
                options=[faq["id"] for faq in filtered],
                key="browse_preview_id",
                format_func=lambda faq_id: next(
                    (f"{f['id']} - {f['question']}" for f in filtered if f["id"] == faq_id),
                    faq_id,
                ),
            )
            record = next(faq for faq in filtered if faq["id"] == choice)
            st.markdown(f"**{record['question']}**")
            st.write(record["answer"])
            st.caption("Paraphrases: " + " · ".join(record["paraphrases"]))


def add_tab(faqs: list[dict[str, Any]]) -> None:
    st.markdown("#### Add a FAQ")
    st.caption(f"The new record will get id **{next_faq_id(faqs)}**.")
    with st.form("add_faq_form", clear_on_submit=True):
        category = st.selectbox("Category", options=list(CATEGORIES), key="add_category")
        question = st.text_input("Question", key="add_question")
        answer = st.text_area("Answer", key="add_answer", height=110)
        keywords = st.text_input(
            "Keywords (comma or semicolon separated)", key="add_keywords"
        )
        paraphrases = st.text_area(
            "Paraphrases (one per line)", key="add_paraphrases", height=90
        )
        submitted = st.form_submit_button("Add FAQ", type="primary")

    if not submitted:
        return
    if not question.strip() or not answer.strip() or not keywords.strip():
        st.error("Question, answer and at least one keyword are required.")
        return

    record = {
        "id": next_faq_id(faqs),
        "category": category,
        "question": question,
        "answer": answer,
        "keywords": [part.strip() for part in keywords.replace(";", ",").split(",") if part.strip()],
        "paraphrases": [line.strip() for line in paraphrases.splitlines() if line.strip()],
    }
    persist([*faqs, record], f"Added {record['id']} to {category}. Retrieval indexes were cleared.")


def edit_tab(faqs: list[dict[str, Any]]) -> None:
    st.markdown("#### Edit a FAQ")
    faq_id = st.selectbox(
        "FAQ to edit",
        options=[faq["id"] for faq in faqs],
        key="edit_select_id",
        format_func=lambda value: next(
            (f"{f['id']} - {f['question']}" for f in faqs if f["id"] == value), value
        ),
    )
    record = get_faq_by_id(faqs, faq_id)
    if record is None:
        st.error("That FAQ no longer exists. Reload the page.")
        return

    with st.form(f"edit_faq_form_{faq_id}"):
        category = st.selectbox(
            "Category",
            options=list(CATEGORIES),
            index=list(CATEGORIES).index(record["category"]),
            key=f"edit_category_{faq_id}",
        )
        question = st.text_input("Question", value=record["question"], key=f"edit_question_{faq_id}")
        answer = st.text_area("Answer", value=record["answer"], height=110, key=f"edit_answer_{faq_id}")
        keywords = st.text_input(
            "Keywords (comma separated)",
            value=", ".join(record["keywords"]),
            key=f"edit_keywords_{faq_id}",
        )
        paraphrases = st.text_area(
            "Paraphrases (one per line)",
            value="\n".join(record["paraphrases"]),
            height=90,
            key=f"edit_paraphrases_{faq_id}",
        )
        submitted = st.form_submit_button("Save changes", type="primary")

    if not submitted:
        return
    if not question.strip() or not answer.strip() or not keywords.strip():
        st.error("Question, answer and at least one keyword are required.")
        return

    updated = {
        "id": faq_id,
        "category": category,
        "question": question,
        "answer": answer,
        "keywords": [part.strip() for part in keywords.split(",") if part.strip()],
        "paraphrases": [line.strip() for line in paraphrases.splitlines() if line.strip()],
    }
    new_dataset = [updated if faq["id"] == faq_id else faq for faq in faqs]
    persist(new_dataset, f"Updated {faq_id}. Retrieval indexes were cleared.")


def delete_tab(faqs: list[dict[str, Any]]) -> None:
    st.markdown("#### Delete a FAQ")
    st.warning(
        "Deleting removes the FAQ from retrieval immediately. A timestamped backup "
        "of faqs.json is written first, so the change can be undone."
    )
    faq_id = st.selectbox(
        "FAQ to delete",
        options=[faq["id"] for faq in faqs],
        key="delete_select_id",
        format_func=lambda value: next(
            (f"{f['id']} - {f['question']}" for f in faqs if f["id"] == value), value
        ),
    )
    confirmed = st.checkbox(
        f"I understand that {faq_id} will be removed from the knowledge base",
        key="delete_confirm",
    )
    if st.button("Delete FAQ", type="primary", disabled=not confirmed, key="delete_button"):
        remaining = [faq for faq in faqs if faq["id"] != faq_id]
        persist(remaining, f"Deleted {faq_id}. Retrieval indexes were cleared.")


def import_export_tab(faqs: list[dict[str, Any]]) -> None:
    st.markdown("#### Export")
    st.download_button(
        "Download faqs.csv",
        data=faqs_to_csv_bytes(faqs),
        file_name="faqs.csv",
        mime="text/csv",
        key="export_faqs",
    )
    st.caption(
        "Columns: id, category, question, answer, keywords, paraphrases. "
        "Multi-value fields use `|` as the separator."
    )

    st.markdown("#### Import")
    uploaded = st.file_uploader("CSV file", type=["csv"], key="import_file")
    mode = st.radio(
        "Import mode",
        options=["Append with new ids", "Replace entire dataset"],
        index=0,
        key="import_mode",
        horizontal=True,
    )
    if uploaded is not None and st.button("Import CSV", type="primary", key="import_button"):
        try:
            records = parse_faq_csv(uploaded.getvalue())
        except FAQAdminError as exc:
            st.error(str(exc))
            return

        if mode.startswith("Replace"):
            merged = replace_dataset(records)
            message = f"Replaced the dataset with {len(merged)} FAQs."
        else:
            added = assign_ids(faqs, records)
            merged = [*faqs, *added]
            message = f"Appended {len(added)} FAQs ({added[0]['id']} to {added[-1]['id']})."
        persist(merged, message + " Retrieval indexes were cleared.")
    st.caption(
        "Imports are validated before writing; unknown categories, empty questions "
        "or answers, and missing keyword lists are rejected with the offending rows."
    )


def render_sidebar(faqs: list[dict[str, Any]]) -> None:
    summary = dataset_summary(faqs)
    with st.sidebar:
        st.markdown("### Dataset")
        st.metric("FAQs", summary["total_faqs"])
        st.metric("Categories", summary["total_categories"])
        st.caption(f"File: `{settings.faq_path.name}`")
        st.caption(
            f"Backups: `{settings.faq_path.stem}_backup_*{settings.faq_path.suffix}` "
            "(newest five kept)"
        )
        st.divider()
        st.caption(
            "Changes are live for every page once saved; the chat page rebuilds "
            "its embeddings on the next question."
        )
        if st.button("Reload page", width="stretch", key="reload_admin"):
            st.rerun()
        st.divider()
        st.markdown("### Counts by category")
        for category, count in summary["category_counts"].items():
            st.caption(f"{category}: {count}")

        render_back_to_site()


def main() -> None:
    st.set_page_config(
        page_title="FAQ Management · Campus Service Chatbot",
        page_icon=":material/tune:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    try:
        faqs = load_for_admin()
    except FAQAdminError as exc:
        st.error(f"The FAQ dataset could not be loaded: {exc}")
        st.stop()

    render_sidebar(faqs)
    render_header(
        "FAQ Management",
        "Maintain the knowledge base that every retrieval algorithm uses. Every "
        "save is validated and backed up first.",
        chips=(
            f"{len(faqs)} FAQs",
            f"{len({faq['category'] for faq in faqs})} categories",
            "backup before write",
        ),
        eyebrow="Knowledge base",
    )
    render_demo_notice()
    show_flash()

    browse, add, edit, delete, io_tab = st.tabs(
        ["Browse", "Add", "Edit", "Delete", "Import / Export"]
    )
    with browse:
        browse_tab(faqs)
    with add:
        add_tab(faqs)
    with edit:
        edit_tab(faqs)
    with delete:
        delete_tab(faqs)
    with io_tab:
        import_export_tab(faqs)

    render_footer()


if __name__ == "__main__":
    main()
