"""
=========================================================
Aloo Sahayak 2.0
History Page
=========================================================

Displays and manages Search and Diagnostic activity.

FIX (v2): the previous version imported from
services/history_service.py, which does not exist in this
project (ModuleNotFoundError). Rather than depend on a
separate file whose existence can't be guaranteed, this
version talks to the backend directly using services/api.py
— the same api_get/api_post/api_delete helpers already used
successfully everywhere else in the app (search_mode.py,
diagnostic_mode.py). No extra file needed.

History itself is still derived from real chat_db data on
the backend (via /history, /history/delete, /history/export
in history_routes.py) — every Search Mode question and every
completed diagnosis already feeds it automatically.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from pathlib import Path
from typing import Any

import streamlit as st

from services.api import APIError, api_delete, api_get, get_response_data
from utils.constants import EMPTY_STATE_IMAGE, PAGES
from utils.helpers import notify
from utils.session import navigate


# ==========================================================
# Asset Paths
# ==========================================================

FRONTEND_DIR = Path(__file__).resolve().parent.parent
EMPTY_STATE_PATH = FRONTEND_DIR / EMPTY_STATE_IMAGE

PAGE_SIZE = 10


# ==========================================================
# Backend Calls (inlined — no separate service file needed)
# ==========================================================

def _get_history(
    *,
    activity_type: str | None = None,
    search: str | None = None,
    page: int = 1,
    page_size: int = PAGE_SIZE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch paginated history entries from the backend."""

    params: dict[str, Any] = {"page": page, "page_size": page_size}

    if activity_type and activity_type.lower() != "all":
        params["type"] = activity_type.lower()

    if search and search.strip():
        params["search"] = search.strip()

    response = api_get("/history", params=params, authenticated=True)
    data = get_response_data(response)

    if not isinstance(data, dict):
        raise APIError("The history service returned an invalid response.")

    entries = data.get("history", [])
    if not isinstance(entries, list):
        entries = []

    meta = {
        "total": data.get("total", len(entries)),
        "page": data.get("page", page),
        "page_size": data.get("page_size", page_size),
        "total_pages": data.get("total_pages", 1),
    }

    return entries, meta


def _delete_history_entry(history_id: str) -> None:
    api_delete(
        "/history/delete",
        params={"history_id": history_id},
        authenticated=True,
    )


def _clear_history() -> None:
    api_delete(
        "/history",
        params={"all": "true"},
        authenticated=True,
    )


def _export_history(export_format: str) -> tuple[bytes, str, str]:
    response = api_get(
        "/history/export",
        params={"format": export_format},
        authenticated=True,
    )

    filename_map = {
        "json": ("aloo_sahayak_history.json", "application/json"),
        "csv": ("aloo_sahayak_history.csv", "text/csv"),
        "txt": ("aloo_sahayak_history.txt", "text/plain"),
    }
    filename, mime_type = filename_map.get(export_format, filename_map["json"])

    return response.content, filename, mime_type


# ==========================================================
# Chat Detail Loading (lazy, on expand)
# ==========================================================

def _load_chat_detail(chat_id: str) -> dict[str, Any] | None:
    """Fetch full message history for one chat, cached per page load."""

    cache_key = f"history_detail_{chat_id}"

    if cache_key in st.session_state:
        return st.session_state[cache_key]

    try:
        response = api_get(f"/api/chats/{chat_id}", authenticated=True)
        data = get_response_data(response)
    except APIError as error:
        notify(f"Could not load this entry: {error}", "error")
        return None

    st.session_state[cache_key] = data if isinstance(data, dict) else None
    return st.session_state[cache_key]


def _extract_diagnosis_summary(detail: dict[str, Any]) -> dict[str, Any] | None:
    """Pull the final phase4 diagnosis out of a chat's messages, if present."""

    for message in reversed(detail.get("messages", [])):
        metadata = message.get("metadata")
        if isinstance(metadata, dict):
            state = metadata.get("phase_diagnosis_state")
            if isinstance(state, dict) and isinstance(state.get("phase4"), dict):
                phase4 = state["phase4"]
                if phase4.get("selected_disease_name") or phase4.get("selected_disease_id"):
                    return phase4

    return None


# ==========================================================
# Header
# ==========================================================

def _render_header() -> None:
    title_column, export_column = st.columns([4, 1], vertical_alignment="center")

    with title_column:
        st.markdown("# 📜 Activity History")
        st.write("Review your previous searches and diagnostic results.")

    with export_column:
        export_format = st.selectbox(
            "Export format",
            options=["json", "csv", "txt"],
            key="history_export_format",
            label_visibility="collapsed",
        )

        if st.button("⬇️ Export", use_container_width=True, key="history_export_btn"):
            try:
                content, filename, mime_type = _export_history(export_format)
                st.download_button(
                    "Download ready — click to save",
                    data=content,
                    file_name=filename,
                    mime=mime_type,
                    key="history_export_download",
                )
            except APIError as error:
                notify(str(error), "error")


# ==========================================================
# Filters
# ==========================================================

def _render_filters() -> tuple[str, str]:
    search_column, type_column = st.columns([3, 1], gap="large")

    with search_column:
        search_text = st.text_input(
            "Search History",
            placeholder="Search titles...",
            key="history_search",
        )

    with type_column:
        activity_type = st.selectbox(
            "Activity Type",
            options=["All", "Search", "Diagnostic"],
            key="history_type_filter",
        )

    return search_text.strip(), activity_type


# ==========================================================
# Entry Rendering
# ==========================================================

def _render_entry(entry: dict[str, Any]) -> None:
    entry_type = entry.get("type", "Activity")
    icon = "🩺" if entry_type == "Diagnostic" else "🔍"
    title = entry.get("title", "Previous Activity")
    timestamp = entry.get("timestamp", "")
    chat_id = entry.get("history_id") or entry.get("chat_id")

    heading = f"{icon} {title}"
    if timestamp:
        heading = f"{heading} — {timestamp}"

    with st.expander(heading, expanded=False):
        st.caption(f"Activity type: {entry_type} • {entry.get('message_count', 0)} messages")

        detail = _load_chat_detail(chat_id)

        if detail is None:
            st.info("Details unavailable.")
        elif entry_type == "Diagnostic":
            diagnosis = _extract_diagnosis_summary(detail)
            if diagnosis:
                disease = (
                    diagnosis.get("selected_disease_name")
                    or diagnosis.get("selected_disease_id")
                )
                confidence = diagnosis.get("confidence")
                st.markdown(f"**Diagnosis:** {disease}")
                if confidence is not None:
                    try:
                        pct = float(confidence)
                        if pct <= 1:
                            pct *= 100
                        st.caption(f"Confidence: {pct:.0f}%")
                    except (TypeError, ValueError):
                        pass
            with st.container():
                for message in detail.get("messages", []):
                    content = message.get("content", "")
                    if content:
                        st.write(f"**{message.get('sender', '')}:** {content}")
        else:
            for message in detail.get("messages", []):
                content = message.get("content", "")
                if content:
                    st.write(f"**{message.get('sender', '')}:** {content}")

        if st.button(
            "🗑️ Delete Entry",
            key=f"history_delete_{chat_id}",
            use_container_width=True,
        ):
            try:
                _delete_history_entry(chat_id)
                st.session_state.pop(f"history_detail_{chat_id}", None)
                notify("History entry deleted.", "success")
                st.rerun()
            except APIError as error:
                notify(str(error), "error")


# ==========================================================
# Empty State
# ==========================================================

def _render_empty_state() -> None:
    with st.container(border=True):
        if EMPTY_STATE_PATH.is_file():
            image_column = st.columns([1, 1, 1])[1]
            with image_column:
                st.image(str(EMPTY_STATE_PATH), width=280)

        st.markdown(
            "<h3 style='text-align:center;'>No activity yet</h3>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<p style='text-align:center;'>Your Search and Diagnostic "
            "Mode activity will appear here.</p>",
            unsafe_allow_html=True,
        )

        search_column, diagnostic_column = st.columns(2)

        with search_column:
            if st.button(
                "🔍 Start a Search",
                type="primary",
                use_container_width=True,
                key="history_start_search",
            ):
                navigate(PAGES["search"])
                st.rerun()

        with diagnostic_column:
            if st.button(
                "🩺 Start a Diagnosis",
                use_container_width=True,
                key="history_start_diagnosis",
            ):
                navigate(PAGES["diagnostic"])
                st.rerun()


# ==========================================================
# Page
# ==========================================================

def render_page() -> None:
    """Render the complete Activity History page."""

    _render_header()
    st.divider()

    search_text, activity_type = _render_filters()

    page = st.session_state.get("history_page", 1)

    try:
        entries, meta = _get_history(
            activity_type=None if activity_type == "All" else activity_type,
            search=search_text or None,
            page=page,
            page_size=PAGE_SIZE,
        )
    except APIError as error:
        notify(f"Could not load history: {error}", "error")
        return

    total = meta.get("total", 0)

    if total == 0 and page == 1:
        _render_empty_state()
        return

    st.caption(f"{len(entries)} of {total} activities shown")

    clear_column = st.columns([4, 1])[1]

    with clear_column:
        if st.button("Clear History", use_container_width=True, key="history_clear"):
            st.session_state["confirm_clear_history"] = True

    if st.session_state.get("confirm_clear_history", False):
        st.warning("This will permanently remove ALL history for your account.")

        confirm_column, cancel_column = st.columns(2)

        with confirm_column:
            if st.button("Confirm Clear", type="primary", use_container_width=True, key="history_confirm_clear"):
                try:
                    _clear_history()
                    notify("History cleared successfully.", "success")
                except APIError as error:
                    notify(str(error), "error")
                st.session_state["confirm_clear_history"] = False
                st.session_state["history_page"] = 1
                st.rerun()

        with cancel_column:
            if st.button("Cancel", use_container_width=True, key="history_cancel_clear"):
                st.session_state["confirm_clear_history"] = False
                st.rerun()

    if not entries:
        st.info("No history entries match the selected filters.")
        return

    for entry in entries:
        _render_entry(entry)

    total_pages = meta.get("total_pages", 1)

    if total_pages > 1:
        st.divider()
        prev_col, page_col, next_col = st.columns([1, 2, 1])

        with prev_col:
            if st.button("◀ Previous", disabled=page <= 1, use_container_width=True, key="history_prev"):
                st.session_state["history_page"] = page - 1
                st.rerun()

        with page_col:
            st.markdown(
                f"<p style='text-align:center;'>Page {page} of {total_pages}</p>",
                unsafe_allow_html=True,
            )

        with next_col:
            if st.button("Next ▶", disabled=page >= total_pages, use_container_width=True, key="history_next"):
                st.session_state["history_page"] = page + 1
                st.rerun()