"""
=========================================================
Aloo Sahayak 2.0
History Panel Component
=========================================================

Displays a compact list of recent Search and Diagnostic
activities.

This component does not modify history data directly.

FIX: this was reading SESSION_KEYS["history"] — a local,
per-browser-session list that nothing in search_mode.py or
diagnostic_mode.py ever writes to (the same dead-state bug
the full History page had). Now calls the backend directly
via services/api.py, the same way frontend/views/history.py
does, with no dependency on a separate history_service.py
file — so it works regardless of whether that file exists.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from typing import Any

import streamlit as st

from services.api import APIError, api_get, get_response_data
from utils.constants import PAGES
from utils.session import navigate


# ==========================================================
# Backend Call
# ==========================================================

def _fetch_recent_history(limit: int) -> list[dict[str, Any]]:
    """Fetch the most recent history entries from the backend."""

    response = api_get(
        "/history",
        params={"page": 1, "page_size": limit},
        authenticated=True,
    )

    data = get_response_data(response)

    if not isinstance(data, dict):
        raise APIError("The history service returned an invalid response.")

    entries = data.get("history", [])
    return entries if isinstance(entries, list) else []


# ==========================================================
# History Formatting
# ==========================================================

def _get_activity_icon(activity_type: str) -> str:
    """Return an icon for a history activity type."""

    normalized_type = (activity_type or "").lower()

    if "diagnostic" in normalized_type:
        return "🩺"

    if "search" in normalized_type:
        return "🔍"

    return "📌"


# ==========================================================
# History Entry
# ==========================================================

def _render_history_entry(
    entry: dict[str, Any],
) -> None:
    """Render one compact history item."""

    icon = _get_activity_icon(entry.get("type", ""))

    text_column, type_column = st.columns(
        [4, 1],
        vertical_alignment="center",
    )

    with text_column:
        st.write(f"{icon} **{entry.get('title', 'Previous Activity')}**")

        timestamp = entry.get("timestamp")
        if timestamp:
            st.caption(timestamp)

    with type_column:
        st.caption(entry.get("type", "Activity"))


# ==========================================================
# Empty / Error States
# ==========================================================

def _render_empty_history() -> None:
    """Render the compact empty-history state."""

    st.info(
        "No recent activity. Start a search or diagnosis "
        "to create your first history entry."
    )


def _render_history_error(error: APIError) -> None:
    """Render a compact error state if the backend call fails."""

    st.warning(f"Could not load recent activity: {error}")


# ==========================================================
# History Panel
# ==========================================================

def render_history_panel(
    *,
    limit: int = 5,
    title: str = "Recent Activity",
    show_all_button: bool = True,
    key: str = "history_panel",
) -> None:
    """Render a compact recent-history panel from the real backend."""

    safe_limit = max(1, int(limit))

    with st.container(border=True):
        st.markdown(f"### 📜 {title}")

        try:
            entries = _fetch_recent_history(safe_limit)
        except APIError as error:
            _render_history_error(error)
            entries = []

        if not entries:
            _render_empty_history()
        else:
            for index, entry in enumerate(entries):
                if index:
                    st.divider()

                _render_history_entry(entry)

        if show_all_button:
            st.divider()

            if st.button(
                "View All History",
                use_container_width=True,
                key=f"{key}_view_all",
            ):
                navigate(PAGES["history"])
                st.rerun()