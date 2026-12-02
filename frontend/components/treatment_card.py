"""
=========================================================
Aloo Sahayak 2.0
Treatment Card Component
=========================================================

Displays treatment and disease-management recommendations.

This component presents backend data only and does not
perform diagnosis or modify session state.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from typing import Any

import streamlit as st


# ==========================================================
# Data Helpers
# ==========================================================

def _get_value(
    treatment: dict[str, Any],
    *keys: str,
):
    """Return the first populated treatment value."""

    for key in keys:
        value = treatment.get(key)

        if value not in (None, "", [], {}):
            return value

    return None


def _normalize_items(value) -> list:
    """Convert treatment content into a displayable list."""

    if value in (None, "", [], {}):
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, tuple):
        return list(value)

    return [value]


# ==========================================================
# Content Rendering
# ==========================================================

def _render_item(item) -> None:
    """Render one treatment item."""

    if isinstance(item, str):
        st.markdown(f"- {item}")
        return

    if not isinstance(item, dict):
        st.markdown(f"- {item}")
        return

    title = (
        item.get("title")
        or item.get("name")
        or item.get("treatment")
        or item.get("product")
    )

    description = (
        item.get("description")
        or item.get("instruction")
        or item.get("instructions")
        or item.get("details")
    )

    dosage = item.get("dosage")
    frequency = item.get("frequency")
    duration = item.get("duration")

    if title:
        st.markdown(f"- **{title}**")
    elif description:
        st.markdown("-")

    if description:
        st.write(description)

    metadata = []

    if dosage:
        metadata.append(f"Dosage: {dosage}")

    if frequency:
        metadata.append(f"Frequency: {frequency}")

    if duration:
        metadata.append(f"Duration: {duration}")

    if metadata:
        st.caption(" • ".join(metadata))


def _render_section(
    title: str,
    icon: str,
    content,
    *,
    expanded: bool = True,
) -> None:
    """Render one treatment section."""

    items = _normalize_items(content)

    if not items:
        return

    with st.expander(
        f"{icon} {title}",
        expanded=expanded,
    ):
        for item in items:
            _render_item(item)


# ==========================================================
# Safety Warning
# ==========================================================

def _render_safety_warning(treatment: dict[str, Any]) -> None:
    """Render treatment safety information."""

    warning = _get_value(
        treatment,
        "warning",
        "warnings",
        "safety",
        "safety_warning",
        "precautions",
    )

    if not warning:
        return

    if isinstance(warning, list):
        warning_text = "\n".join(
            f"- {item}" for item in warning
        )
    else:
        warning_text = str(warning)

    st.warning(
        f"Safety precautions:\n\n{warning_text}"
    )


# ==========================================================
# Treatment Card
# ==========================================================

def render_treatment_card(
    treatment: dict[str, Any] | list | str | None,
    *,
    title: str = "Treatment Recommendations",
) -> None:
    """Render complete treatment guidance."""

    if not treatment:
        st.info("No treatment recommendation is available.")
        return

    if isinstance(treatment, str):
        treatment = {
            "treatment": treatment,
        }

    if isinstance(treatment, list):
        treatment = {
            "treatment": treatment,
        }

    if not isinstance(treatment, dict):
        st.error("Treatment information has an unsupported format.")
        return

    with st.container(border=True):
        st.markdown(f"### 💊 {title}")

        summary = _get_value(
            treatment,
            "summary",
            "overview",
            "description",
        )

        if summary:
            st.write(summary)

        immediate_actions = _get_value(
            treatment,
            "immediate_actions",
            "immediate_steps",
            "first_aid",
        )

        general_treatment = _get_value(
            treatment,
            "treatment",
            "recommendations",
            "management",
        )

        organic_treatment = _get_value(
            treatment,
            "organic_treatment",
            "organic",
            "biological_control",
        )

        chemical_treatment = _get_value(
            treatment,
            "chemical_treatment",
            "chemical",
            "medications",
            "pesticides",
            "fungicides",
        )

        cultural_control = _get_value(
            treatment,
            "cultural_control",
            "field_management",
            "crop_management",
        )

        prevention = _get_value(
            treatment,
            "prevention",
            "preventive_measures",
            "future_prevention",
        )

        _render_section(
            "Immediate Actions",
            "🚨",
            immediate_actions,
        )

        _render_section(
            "Recommended Treatment",
            "💊",
            general_treatment,
        )

        _render_section(
            "Organic and Biological Options",
            "🌿",
            organic_treatment,
            expanded=False,
        )

        _render_section(
            "Chemical Treatment",
            "🧪",
            chemical_treatment,
            expanded=False,
        )

        _render_section(
            "Field Management",
            "🚜",
            cultural_control,
            expanded=False,
        )

        _render_section(
            "Prevention",
            "🛡️",
            prevention,
            expanded=False,
        )

        _render_safety_warning(treatment)

        st.caption(
            "Use agricultural chemicals only according to their "
            "label and guidance from a qualified local expert."
        )