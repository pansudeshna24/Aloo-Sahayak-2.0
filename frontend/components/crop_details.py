"""
=========================================================
Aloo Sahayak 2.0
Crop Details Component
=========================================================

Optional crop and field information for Disease Diagnosis.

Crop details are supporting evidence only.
They are NOT required to run the 8-question diagnosis.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from datetime import date
from typing import Any

import streamlit as st

from utils.helpers import notify
from utils.session import (
    get_crop_details,
    set_crop_details,
)


# ==========================================================
# Field Options
# ==========================================================

POTATO_VARIETIES = [
    "Select variety",
    "Kufri Jyoti",
    "Kufri Pukhraj",
    "Kufri Bahar",
    "Kufri Chandramukhi",
    "Kufri Chipsona",
    "Kufri Sindhuri",
    "Local Variety",
    "Other",
]

AFFECTED_PARTS = [
    "Select affected part",
    "Leaves",
    "Stem",
    "Tubers",
    "Roots",
    "Whole Plant",
    "Multiple Parts",
]

SOIL_TYPES = [
    "Select soil type",
    "Sandy",
    "Sandy Loam",
    "Loam",
    "Clay Loam",
    "Clay",
    "Unknown",
]

IRRIGATION_METHODS = [
    "Select irrigation method",
    "Drip Irrigation",
    "Sprinkler Irrigation",
    "Furrow Irrigation",
    "Flood Irrigation",
    "Rain-fed",
    "Other",
]

WEATHER_CONDITIONS = [
    "Select recent weather",
    "Dry and Sunny",
    "Hot and Humid",
    "Cool and Humid",
    "Heavy Rainfall",
    "Cloudy",
    "Rapidly Changing",
    "Unknown",
]


# ==========================================================
# Default Helpers
# ==========================================================

def _get_saved_value(
    details: dict[str, Any],
    key: str,
    default,
):
    """Return a saved form value or its default."""

    value = details.get(key, default)

    return default if value in (None, "") else value


def _get_option_index(
    options: list[str],
    value: str,
) -> int:
    """Return the index of a saved selectbox option."""

    try:
        return options.index(value)
    except ValueError:
        return 0


def _get_saved_date(
    details: dict[str, Any],
) -> date:
    """Return the saved observation date."""

    saved_date = details.get("observation_date")

    if isinstance(saved_date, date):
        return saved_date

    if isinstance(saved_date, str):
        try:
            return date.fromisoformat(saved_date)
        except ValueError:
            pass

    return date.today()


# ==========================================================
# Crop Details Form
# ==========================================================

def render_crop_details(
    *,
    key: str = "crop_details",
) -> dict[str, Any] | None:
    """
    Render optional crop and field information.

    IMPORTANT:
        This function never blocks the diagnosis workflow.

    Returns:
        Saved/entered crop details when submitted.
        Existing saved details when available.
        None when the farmer has not entered any details.
    """

    saved_details = get_crop_details()

    if not isinstance(saved_details, dict):
        saved_details = {}

    with st.container(border=True):

        st.markdown("### 🌱 Crop and Field Details")

        st.caption(
            "Optional: provide any available crop or field information "
            "to improve the diagnosis. You can skip this section."
        )

        with st.form(
            f"{key}_form",
            clear_on_submit=False,
            border=False,
        ):

            variety_column, age_column = st.columns(2)

            with variety_column:
                potato_variety = st.selectbox(
                    "Potato Variety",
                    options=POTATO_VARIETIES,
                    index=_get_option_index(
                        POTATO_VARIETIES,
                        _get_saved_value(
                            saved_details,
                            "potato_variety",
                            POTATO_VARIETIES[0],
                        ),
                    ),
                )

            with age_column:
                crop_age_days = st.number_input(
                    "Crop Age (days)",
                    min_value=0,
                    max_value=300,
                    value=int(
                        _get_saved_value(
                            saved_details,
                            "crop_age_days",
                            0,
                        )
                    ),
                    step=1,
                )

            location = st.text_input(
                "Farm Location",
                value=_get_saved_value(
                    saved_details,
                    "location",
                    "",
                ),
                placeholder="Village, district, and state",
            )

            part_column, date_column = st.columns(2)

            with part_column:
                affected_part = st.selectbox(
                    "Affected Crop Part",
                    options=AFFECTED_PARTS,
                    index=_get_option_index(
                        AFFECTED_PARTS,
                        _get_saved_value(
                            saved_details,
                            "affected_part",
                            AFFECTED_PARTS[0],
                        ),
                    ),
                )

            with date_column:
                observation_date = st.date_input(
                    "Date Symptoms Were Observed",
                    value=_get_saved_date(saved_details),
                    max_value=date.today(),
                )

            soil_column, irrigation_column = st.columns(2)

            with soil_column:
                soil_type = st.selectbox(
                    "Soil Type",
                    options=SOIL_TYPES,
                    index=_get_option_index(
                        SOIL_TYPES,
                        _get_saved_value(
                            saved_details,
                            "soil_type",
                            SOIL_TYPES[0],
                        ),
                    ),
                )

            with irrigation_column:
                irrigation_method = st.selectbox(
                    "Irrigation Method",
                    options=IRRIGATION_METHODS,
                    index=_get_option_index(
                        IRRIGATION_METHODS,
                        _get_saved_value(
                            saved_details,
                            "irrigation_method",
                            IRRIGATION_METHODS[0],
                        ),
                    ),
                )

            recent_weather = st.selectbox(
                "Recent Weather Conditions",
                options=WEATHER_CONDITIONS,
                index=_get_option_index(
                    WEATHER_CONDITIONS,
                    _get_saved_value(
                        saved_details,
                        "recent_weather",
                        WEATHER_CONDITIONS[0],
                    ),
                ),
            )

            symptoms = st.text_area(
                "Visible Symptoms",
                value=_get_saved_value(
                    saved_details,
                    "symptoms",
                    "",
                ),
                placeholder=(
                    "Optional: describe spots, discoloration, "
                    "wilting, rotting, lesions, insects, or other symptoms."
                ),
                height=120,
                max_chars=1500,
            )

            additional_notes = st.text_area(
                "Additional Notes",
                value=_get_saved_value(
                    saved_details,
                    "additional_notes",
                    "",
                ),
                placeholder=(
                    "Optional: pesticide use, fertilizer application, "
                    "rainfall, irrigation, nearby crop problems, etc."
                ),
                height=90,
                max_chars=1000,
            )

            submitted = st.form_submit_button(
                "Save Crop Details",
                type="primary",
                use_container_width=True,
            )

    # ------------------------------------------------------
    # Form not submitted
    # ------------------------------------------------------

    if not submitted:
        return saved_details or None

    # ------------------------------------------------------
    # Build details
    # ------------------------------------------------------

    crop_details = {
        "potato_variety": (
            ""
            if potato_variety == POTATO_VARIETIES[0]
            else potato_variety
        ),
        "crop_age_days": crop_age_days,
        "location": location.strip(),
        "affected_part": (
            ""
            if affected_part == AFFECTED_PARTS[0]
            else affected_part
        ),
        "observation_date": observation_date.isoformat(),
        "soil_type": (
            ""
            if soil_type == SOIL_TYPES[0]
            else soil_type
        ),
        "irrigation_method": (
            ""
            if irrigation_method == IRRIGATION_METHODS[0]
            else irrigation_method
        ),
        "recent_weather": (
            ""
            if recent_weather == WEATHER_CONDITIONS[0]
            else recent_weather
        ),
        "symptoms": symptoms.strip(),
        "additional_notes": additional_notes.strip(),
    }

    # ------------------------------------------------------
    # Remove completely empty information
    # ------------------------------------------------------

    has_information = any(
        value not in ("", None, 0)
        for value in crop_details.values()
    )

    if not has_information:
        set_crop_details({})
        notify(
            "Crop details skipped. You can continue with the "
            "8 symptom questions.",
            "info",
        )
        return {}

    # ------------------------------------------------------
    # Save
    # ------------------------------------------------------

    set_crop_details(crop_details)

    notify(
        "Crop details saved. They will be used as optional "
        "supporting information.",
        "success",
    )

    return crop_details