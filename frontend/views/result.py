"""
=========================================================
Aloo Sahayak 2.0
Result Page
=========================================================

Displays the latest Search or Diagnostic result.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from typing import Any

import streamlit as st

from components.confidence_meter import render_confidence_meter
from components.followup_chat import render_followup_chat
from components.result_card import render_result_card
from components.source_card import render_sources
from components.treatment_card import render_treatment_card
from utils.constants import PAGES
from utils.helpers import download_json
from utils.session import (
    get_session_value,
    navigate,
    reset_diagnostic,
)


# ==========================================================
# Result Helpers
# ==========================================================

def _get_latest_result() -> tuple[dict[str, Any] | None, str]:
    """Return the latest result and its type."""

    diagnostic_result = get_session_value(
        "diagnostic_result"
    )

    if isinstance(diagnostic_result, dict):
        return diagnostic_result, "diagnostic"

    search_result = get_session_value("search_result")

    if isinstance(search_result, dict):
        return search_result, "search"

    return None, "unknown"


def _get_confidence(result: dict[str, Any]):
    """Extract confidence from a result."""

    return (
        result.get("confidence")
        or result.get("confidence_score")
        or result.get("probability")
    )


def _get_treatment(result: dict[str, Any]):
    """Extract treatment information from a result."""

    return (
        result.get("treatment")
        or result.get("treatment_plan")
        or result.get("recommendations")
        or result.get("management")
    )


# ==========================================================
# Empty State
# ==========================================================

def _render_empty_state() -> None:
    """Render navigation when no result exists."""

    with st.container(border=True):
        st.markdown("## No Result Available")

        st.info(
            "Complete a search or guided diagnosis to view "
            "its result here."
        )

        search_column, diagnostic_column = st.columns(2)

        with search_column:
            if st.button(
                "🔍 Open Search Mode",
                type="primary",
                use_container_width=True,
                key="result_open_search",
            ):
                navigate(PAGES["search"])
                st.rerun()

        with diagnostic_column:
            if st.button(
                "🩺 Start Diagnosis",
                use_container_width=True,
                key="result_open_diagnostic",
            ):
                navigate(PAGES["diagnostic"])
                st.rerun()


# ==========================================================
# Header
# ==========================================================

def _render_header(
    result: dict[str, Any],
    result_type: str,
) -> None:
    """Render the result page heading and download action."""

    title = (
        "Diagnostic Result"
        if result_type == "diagnostic"
        else "Search Result"
    )

    icon = "🩺" if result_type == "diagnostic" else "🔍"

    heading_column, download_column = st.columns(
        [4, 1],
        vertical_alignment="center",
    )

    with heading_column:
        st.markdown(f"# {icon} {title}")

        st.write(
            "Review the AI-generated analysis and supporting "
            "recommendations below."
        )

    with download_column:
        download_json(
            result,
            filename=f"aloo_sahayak_{result_type}_result.json",
        )


# ==========================================================
# Main Result
# ==========================================================

def _render_main_result(
    result: dict[str, Any],
    result_type: str,
) -> None:
    """Render the primary result card."""

    render_result_card(
        result,
        title=(
            "Diagnosis"
            if result_type == "diagnostic"
            else "Aloo Sahayak Answer"
        ),
        icon=(
            "🩺"
            if result_type == "diagnostic"
            else "🌱"
        ),
        show_confidence=False,
        show_recommendations=False,
    )


# ==========================================================
# Supporting Information
# ==========================================================

def _render_supporting_information(
    result: dict[str, Any],
    result_type: str,
) -> None:
    """Render confidence and treatment information."""

    confidence = _get_confidence(result)
    treatment = _get_treatment(result)

    if result_type == "diagnostic":
        confidence_column, treatment_column = st.columns(
            [1, 1.5],
            gap="large",
        )

        with confidence_column:
            render_confidence_meter(confidence)

        with treatment_column:
            if treatment:
                render_treatment_card(treatment)
            else:
                st.info(
                    "No treatment recommendation was returned."
                )

    elif treatment:
        render_treatment_card(treatment)


# ==========================================================
# Sources
# ==========================================================

def _render_result_sources(
    result: dict[str, Any],
) -> None:
    """Render sources associated with the result."""

    sources = result.get("sources", [])

    if isinstance(sources, list):
        render_sources(
            sources,
            title="Sources and References",
            expanded=False,
        )


# ==========================================================
# Actions
# ==========================================================

def _render_result_actions(
    result_type: str,
) -> None:
    """Render result navigation actions."""

    st.divider()

    home_column, repeat_column = st.columns(2)

    with home_column:
        if st.button(
            "🏠 Return Home",
            use_container_width=True,
            key="result_return_home",
        ):
            navigate(PAGES["home"])
            st.rerun()

    with repeat_column:
        if result_type == "diagnostic":
            label = "🔄 Start New Diagnosis"
        else:
            label = "🔍 Ask Another Question"

        if st.button(
            label,
            type="primary",
            use_container_width=True,
            key="result_repeat_action",
        ):
            if result_type == "diagnostic":
                reset_diagnostic()
                navigate(PAGES["diagnostic"])
            else:
                navigate(PAGES["search"])

            st.rerun()


# ==========================================================
# Result Page
# ==========================================================

def render_page() -> None:
    """Render the complete Result page."""

    result, result_type = _get_latest_result()

    if result is None:
        _render_empty_state()
        return

    _render_header(result, result_type)

    st.divider()

    _render_main_result(result, result_type)
    _render_supporting_information(result, result_type)
    _render_result_sources(result)

    if result_type == "search":
        st.divider()
        render_followup_chat(
            title="Ask a Follow-up Question",
            key="result_followup_chat",
        )

    _render_result_actions(result_type)