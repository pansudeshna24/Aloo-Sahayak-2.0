"""
=========================================================
Aloo Sahayak 2.0
Result Card Component
=========================================================

Reusable card for displaying Search and Diagnostic results.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from html import escape
from typing import Any

import streamlit as st

from utils.constants import (
    CONFIDENCE_COLORS,
    SEVERITY_COLORS,
)
from utils.helpers import render_html


# ==========================================================
# Confidence Helpers
# ==========================================================

def _normalize_confidence(value) -> float | None:
    """Convert confidence into a percentage from 0 to 100."""

    if value is None:
        return None

    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None

    if confidence <= 1:
        confidence *= 100

    return max(
        0.0,
        min(confidence, 100.0),
    )


def _get_confidence_level(
    confidence: float,
) -> str:
    """Return the level for a confidence percentage."""

    if confidence < 20:
        return "very_low"

    if confidence < 40:
        return "low"

    if confidence < 70:
        return "medium"

    if confidence < 90:
        return "high"

    return "very_high"


def _format_confidence_level(
    level: str,
) -> str:
    """Convert a confidence key into a display label."""

    return level.replace("_", " ").title()


# ==========================================================
# Result Extraction
# ==========================================================

def _get_first_value(
    result: dict[str, Any],
    keys: tuple[str, ...],
):
    """Return the first populated value from a result."""

    for key in keys:
        value = result.get(key)

        if value not in (None, "", [], {}):
            return value

    return None


# ==========================================================
# Diagnosis
# ==========================================================

def _render_diagnosis(
    result: dict[str, Any],
) -> None:
    """Render a detected disease or diagnosis."""

    diagnosis = _get_first_value(
        result,
        (
            "diagnosis",
            "disease",
            "predicted_class",
            "condition",
        ),
    )

    if not diagnosis:
        return

    st.markdown("#### Detected Condition")
    st.markdown(f"## 🥔 {diagnosis}")


# ==========================================================
# Severity
# ==========================================================

def _render_severity(
    result: dict[str, Any],
) -> None:
    """Render result severity."""

    severity = result.get("severity")

    if not severity:
        return

    severity_text = str(severity).title()

    color = SEVERITY_COLORS.get(
        severity_text,
        "#64748B",
    )

    render_html(
        f"""
        <div style="margin:0.5rem 0 1rem;">
            <span
                style="
                    display:inline-block;
                    padding:0.3rem 0.75rem;
                    border-radius:999px;
                    background:{color};
                    color:white;
                    font-size:0.85rem;
                    font-weight:700;
                "
            >
                Severity: {escape(severity_text)}
            </span>
        </div>
        """
    )


# ==========================================================
# Confidence
# ==========================================================

def _render_confidence(
    result: dict[str, Any],
) -> None:
    """Render confidence information."""

    confidence = _normalize_confidence(
        _get_first_value(
            result,
            (
                "confidence",
                "confidence_score",
                "probability",
            ),
        )
    )

    if confidence is None:
        return

    level = _get_confidence_level(confidence)
    color = CONFIDENCE_COLORS[level]

    st.markdown("#### Confidence")

    score_column, level_column = st.columns(2)

    with score_column:
        st.metric(
            "Confidence Score",
            f"{confidence:.1f}%",
        )

    with level_column:
        st.metric(
            "Confidence Level",
            _format_confidence_level(level),
        )

    st.progress(confidence / 100)

    render_html(
        f"""
        <div
            style="
                width:100%;
                height:4px;
                margin-top:-0.75rem;
                margin-bottom:1rem;
                border-radius:4px;
                background:{color};
            "
        ></div>
        """
    )


# ==========================================================
# Answer or Summary
# ==========================================================

def _render_answer(
    result: dict[str, Any],
) -> None:
    """Render the primary result explanation."""

    answer = _get_first_value(
        result,
        (
            "answer",
            "response",
            "summary",
            "description",
            "result",
        ),
    )

    if not answer:
        return

    st.markdown("#### Analysis")

    if isinstance(answer, (dict, list)):
        st.json(answer)
    else:
        st.markdown(str(answer))


# ==========================================================
# Recommendations
# ==========================================================

def _render_recommendations(
    result: dict[str, Any],
) -> None:
    """Render recommendations included in a result."""

    recommendations = _get_first_value(
        result,
        (
            "recommendations",
            "suggestions",
            "next_steps",
        ),
    )

    if not recommendations:
        return

    st.markdown("#### Recommended Next Steps")

    if isinstance(recommendations, str):
        st.markdown(recommendations)
        return

    if isinstance(recommendations, list):
        for recommendation in recommendations:
            if isinstance(recommendation, dict):
                text = (
                    recommendation.get("title")
                    or recommendation.get("text")
                    or recommendation.get("description")
                )
            else:
                text = recommendation

            if text:
                st.markdown(f"- {text}")

        return

    st.json(recommendations)


# ==========================================================
# Result Card
# ==========================================================

def render_result_card(
    result: dict[str, Any] | None,
    *,
    title: str = "Analysis Result",
    icon: str = "🌱",
    show_confidence: bool = True,
    show_recommendations: bool = True,
) -> None:
    """Render a complete Search or Diagnostic result card."""

    if not result:
        st.info("No result is available yet.")
        return

    if not isinstance(result, dict):
        st.error(
            "The result has an unsupported format."
        )
        return

    with st.container(border=True):
        st.markdown(f"### {icon} {title}")

        _render_diagnosis(result)
        _render_severity(result)

        if show_confidence:
            _render_confidence(result)

        _render_answer(result)

        if show_recommendations:
            _render_recommendations(result)