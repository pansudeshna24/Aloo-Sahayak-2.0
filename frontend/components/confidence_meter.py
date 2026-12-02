"""
=========================================================
Aloo Sahayak 2.0
Confidence Meter Component
=========================================================

Displays model confidence for diagnostic predictions.

This component is presentation-only.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import streamlit as st

from utils.constants import CONFIDENCE_COLORS
from utils.helpers import render_html

# ==========================================================
# Confidence Helpers
# ==========================================================

def normalize_confidence(value) -> float | None:
    """Normalize confidence into a 0–100 percentage."""

    if value is None:
        return None

    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None

    if confidence <= 1:
        confidence *= 100

    return max(0.0, min(confidence, 100.0))


def get_confidence_level(confidence: float) -> str:
    """Return the category for a confidence percentage."""

    if confidence < 20:
        return "very_low"

    if confidence < 40:
        return "low"

    if confidence < 70:
        return "medium"

    if confidence < 90:
        return "high"

    return "very_high"


def get_confidence_description(level: str) -> str:
    """Return a user-friendly confidence explanation."""

    descriptions = {
        "very_low": (
            "The result is highly uncertain. Upload a clearer "
            "image and consult an agricultural expert."
        ),
        "low": (
            "The result has limited confidence. Additional crop "
            "information may improve the diagnosis."
        ),
        "medium": (
            "The result is moderately reliable but should be "
            "checked against field symptoms."
        ),
        "high": (
            "The result has strong model confidence. Confirm it "
            "using the visible crop symptoms."
        ),
        "very_high": (
            "The model has very strong confidence in this result."
        ),
    }

    return descriptions[level]


# ==========================================================
# Confidence Meter
# ==========================================================

def render_confidence_meter(
    confidence,
    *,
    title: str = "Diagnosis Confidence",
    show_description: bool = True,
) -> float | None:
    """
    Render confidence metrics and a progress indicator.

    Returns the normalized percentage, or None when the
    supplied confidence value is invalid.
    """

    normalized_confidence = normalize_confidence(confidence)

    with st.container(border=True):
        st.markdown(f"### 📊 {title}")

        if normalized_confidence is None:
            st.info("Confidence information is not available.")
            return None

        level = get_confidence_level(normalized_confidence)
        level_label = level.replace("_", " ").title()
        color = CONFIDENCE_COLORS[level]

        score_column, level_column = st.columns(2)

        with score_column:
            st.metric(
                "Confidence Score",
                f"{normalized_confidence:.1f}%",
            )

        with level_column:
            st.metric(
                "Confidence Level",
                level_label,
            )

        st.progress(normalized_confidence / 100)

        render_html(
            f"""
            <div
                style="
                    width:100%;
                    height:6px;
                    margin-top:-0.75rem;
                    margin-bottom:0.75rem;
                    border-radius:999px;
                    background:{color};
                "
            ></div>
            """
        )

        if show_description:
            st.write(
                get_confidence_description(level)
            )

        if level in {"very_low", "low"}:
            st.warning(
                "Do not make treatment decisions from this result "
                "alone. Collect more evidence or consult an expert."
            )

    return normalized_confidence