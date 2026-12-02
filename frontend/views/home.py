"""
=========================================================
Aloo Sahayak 2.0
Home Page
=========================================================

Authenticated dashboard for selecting application modes.

Features:
- Fully multilingual UI using utils.i18n
- Disease Diagnosis navigation
- Recent activity
- Farmer-friendly quick tips
- Weather placeholder

The diagnostic mode is presented as "Disease Diagnosis".
=========================================================
"""

from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Tuple

import streamlit as st

from utils.constants import (
    PAGES,
    POTATO_BANNER,
    SUPPORTED_FEATURES,
)
from utils.helpers import render_html
from utils.i18n import t
from utils.session import (
    get_current_user,
    get_session_value,
    navigate,
    set_mode,
)


# ==========================================================
# Project Paths
# ==========================================================

FRONTEND_DIR = Path(__file__).resolve().parent.parent
BANNER_PATH = FRONTEND_DIR / POTATO_BANNER


# ==========================================================
# Navigation
# ==========================================================

def _open_mode(mode: str, page: str) -> None:
    """
    Select an application mode and navigate to its page.

    Existing mode/session behaviour is preserved.
    """

    set_mode(mode)
    navigate(page)
    st.rerun()


# ==========================================================
# Greeting
# ==========================================================

def _get_greeting() -> str:
    """
    Return a translated greeting based on the current time.
    """

    current_hour = datetime.now().hour

    if current_hour < 12:
        return t(
            "home.greeting.morning",
            default="Good morning",
        )

    if current_hour < 17:
        return t(
            "home.greeting.afternoon",
            default="Good afternoon",
        )

    return t(
        "home.greeting.evening",
        default="Good evening",
    )


# ==========================================================
# Welcome Section
# ==========================================================

def render_welcome_section() -> None:
    """
    Render the personalized farmer welcome section.
    """

    user = get_current_user()

    username = escape(
        str(
            user.get("username")
            or t(
                "common.farmer",
                default="Farmer",
            )
        )
    )

    greeting = _get_greeting()

    welcome_message = escape(
        t(
            "home.welcome_message",
            default=(
                "How can Aloo Sahayak help you protect "
                "your crop today?"
            ),
        )
    )

    render_html(
        f"""
        <div style="margin-bottom:1.5rem;">
            <h1 style="margin-bottom:0.35rem;">
                {greeting}, {username} 👋
            </h1>

            <p
                style="
                    font-size:1.05rem;
                    opacity:0.75;
                    margin:0;
                "
            >
                {welcome_message}
            </p>
        </div>
        """
    )


# ==========================================================
# Disease Diagnosis Card
# ==========================================================

def render_diagnostic_mode_card() -> None:
    """
    Render Disease Diagnosis mode card.
    """

    with st.container(border=True):

        st.markdown(
            f"## 🩺 {t('home.diagnosis.title', default='Disease Diagnosis')}"
        )

        st.write(
            t(
                "home.diagnosis.description",
                default=(
                    "Tell us what you have noticed in your potato crop. You can add a "
                    "picture if you wish, or simply answer a few easy questions. "
                    "We will guide you step by step."
                ),
            )
        )

        diagnosis_features = [

            t(
                "home.diagnosis.feature_crop_details",
                default="Enter crop and field details",
            ),

            t(
                "home.diagnosis.feature_image",
                default="You may upload a clear picture of your potato plant (optional)",
            ),

            t(
                "home.diagnosis.feature_questions",
                default="Answer simple questions about the symptoms you can see",
            ),

            t(
                "home.diagnosis.feature_review",
                default="Review your answers before we suggest possible causes",
            ),

            t(
                "home.diagnosis.feature_result",
                default="Get guidance on what may be affecting your crop and what to do next",
            ),

        ]

        for feature in diagnosis_features:
            st.markdown(f"- {feature}")

        if st.button(
            t(
                "home.diagnosis.start_button",
                default="Check My Potato Crop",
            ),
            type="primary",
            use_container_width=True,
            key="home_open_disease_diagnosis",
        ):

            _open_mode(
                "Diagnostic Mode",
                PAGES["diagnostic"],
            )


# ==========================================================
# Mode Selection
# ==========================================================

def render_mode_selection() -> None:
    """Render the single, farmer-friendly disease diagnosis entry point."""

    st.markdown(
        f"## {t('home.choose_mode', default='Check Your Potato Crop')}"
    )

    render_diagnostic_mode_card()


# ==========================================================
# Activity Formatting
# ==========================================================

def _format_activity(
    activity: Any,
) -> Tuple[str, str]:
    """
    Convert history activity data into displayable title and timestamp.

    Existing history formats are supported.
    """

    if isinstance(activity, str):

        return activity, ""

    if not isinstance(activity, dict):

        return (
            t(
                "home.previous_activity",
                default="Previous activity",
            ),
            "",
        )

    title = (

        activity.get("title")

        or activity.get("query")

        or activity.get("disease")

        or activity.get("type")

        or t(
            "home.previous_activity",
            default="Previous activity",
        )

    )

    timestamp = (

        activity.get("timestamp")

        or activity.get("created_at")

        or activity.get("date")

        or ""

    )

    return (
        str(title),
        str(timestamp),
    )


# ==========================================================
# Recent Activity
# ==========================================================

def render_recent_activity() -> None:
    """
    Render recent farmer activity.
    """

    history = get_session_value(
        "history",
        [],
    )

    if not isinstance(history, list):

        history = []

    with st.container(border=True):

        st.markdown(
            f"### 📜 {t('home.recent_activity.title', default='Recent Activity')}"
        )

        if not history:

            st.info(
                t(
                    "home.recent_activity.empty",
                    default=(
                        "No recent activity yet. Start a crop diagnosis to see it here."
                    ),
                )
            )

            return

        for index, activity in enumerate(

            reversed(history[-5:]),

            start=1,

        ):

            title, timestamp = _format_activity(activity)

            activity_column, time_column = st.columns(

                [4, 1],

                vertical_alignment="center",

            )

            with activity_column:

                st.write(
                    f"**{index}. {title}**"
                )

            with time_column:

                if timestamp:

                    st.caption(timestamp)


# ==========================================================
# Quick Tips
# ==========================================================

def render_quick_tips() -> None:
    """
    Render farmer-friendly quick tips.
    """

    tips = [

        t(
            "home.quick_tips.tip_1",
            default=(
                "Upload clear, well-lit images showing the affected "
                "leaf or tuber."
            ),
        ),

        t(
            "home.quick_tips.tip_2",
            default=(
                "Photograph both healthy and affected areas for "
                "better comparison."
            ),
        ),

        t(
            "home.quick_tips.tip_3",
            default=(
                "Avoid applying treatment before confirming the "
                "likely disease."
            ),
        ),

        t(
            "home.quick_tips.tip_4",
            default=(
                "Record recent rainfall, irrigation, and field "
                "symptoms."
            ),
        ),

    ]

    with st.container(border=True):

        st.markdown(
            f"### 💡 {t('home.quick_tips.title', default='Quick Tips')}"
        )

        for tip in tips:

            st.markdown(
                f"- {tip}"
            )


# ==========================================================
# Weather Summary
# ==========================================================

def render_weather_summary() -> None:
    """
    Render weather information or the weather placeholder.

    The existing SUPPORTED_FEATURES gate is preserved.
    """

    with st.container(border=True):

        st.markdown(
            f"### 🌦️ {t('home.weather.title', default='Weather')}"
        )

        if not SUPPORTED_FEATURES.get(

            "weather",

            False,

        ):

            st.info(

                t(
                    "home.weather.coming_soon",
                    default=(
                        "Weather insights will be available soon."
                    ),
                )

            )

            return

        st.write(

            t(
                "home.weather.description",
                default=(
                    "Connect the weather service to display local "
                    "temperature, humidity, rainfall, and disease-risk "
                    "information."
                ),
            )

        )


# ==========================================================
# Dashboard Information
# ==========================================================

def render_dashboard_information() -> None:
    """
    Render activity, farmer tips and weather summary.
    """

    activity_column, tips_column, weather_column = st.columns(

        [1.4, 1, 1],

        gap="large",

    )

    with activity_column:

        render_recent_activity()

    with tips_column:

        render_quick_tips()

    with weather_column:

        render_weather_summary()


# ==========================================================
# Main Page Renderer
# ==========================================================

def render_page() -> None:
    """
    Render the complete multilingual Home page.
    """

    render_welcome_section()

    render_mode_selection()

    st.write("")

    st.divider()

    render_dashboard_information()