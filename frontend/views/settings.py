"""
=========================================================
Aloo Sahayak 2.0
Settings Page
=========================================================

Provides application preferences, accessibility controls,
feature information, and local data-management actions.

Multilingual support:
- All static Settings page labels use the central i18n utility.
- Language selector, theme toggle and session APIs remain intact.
- Existing state keys, reset actions, logout behavior and layout
  are preserved.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import streamlit as st

from components.language_selector import render_language_selector
from components.theme_toggle import render_theme_toggle
from utils.constants import (
    APP_VERSION,
    SUPPORTED_FEATURES,
)
from utils.helpers import notify
from utils.i18n import t
from utils.session import (
    enable_voice,
    get_language,
    get_theme,
    is_voice_enabled,
    logout_user,
    reset_diagnostic,
    reset_search,
)


# ==========================================================
# Translation Helper
# ==========================================================

def _text(
    key: str,
    fallback: str,
) -> str:
    """Return a translated UI string with an English fallback."""

    return t(
        key,
        default=fallback,
    )


# ==========================================================
# Header
# ==========================================================

def _render_header() -> None:
    """Render the Settings page heading."""

    st.markdown(
        "# ⚙️ "
        + _text(
            "settings.title",
            "Settings",
        )
    )

    st.write(
        _text(
            "settings.description",
            "Manage your display, language, accessibility, "
            "and local application data.",
        )
    )


# ==========================================================
# Appearance
# ==========================================================

def _render_appearance_settings() -> None:
    """Render theme and display preferences."""

    with st.container(border=True):
        st.markdown(
            "### 🎨 "
            + _text(
                "settings.appearance",
                "Appearance",
            )
        )

        st.write(
            _text(
                "settings.appearance_description",
                "Choose the visual theme used throughout "
                "Aloo Sahayak.",
            )
        )

        render_theme_toggle()


# ==========================================================
# Language
# ==========================================================

def _render_language_settings() -> None:
    """Render application language preferences."""

    with st.container(border=True):
        st.markdown(
            "### 🌐 "
            + _text(
                "settings.language",
                "Language",
            )
        )

        st.write(
            _text(
                "settings.language_description",
                "Choose the language used for questions and "
                "AI-generated responses.",
            )
        )

        render_language_selector()

        st.caption(
            _text(
                "settings.current_language",
                "Current language: {language}",
            ).format(language=get_language())
        )


# ==========================================================
# Accessibility
# ==========================================================

def _render_accessibility_settings() -> None:
    """Render voice and accessibility preferences."""

    with st.container(border=True):
        st.markdown(
            "### ♿ "
            + _text(
                "settings.accessibility",
                "Accessibility",
            )
        )

        current_voice_setting = is_voice_enabled()

        voice_enabled = st.toggle(
            _text(
                "settings.enable_voice",
                "Enable Voice Features",
            ),
            value=current_voice_setting,
            key="settings_voice_enabled",
            help=_text(
                "settings.voice_help",
                "Allow voice input and text-to-speech features "
                "where available.",
            ),
        )

        if voice_enabled != current_voice_setting:
            enable_voice(voice_enabled)

            notify(
                _text(
                    (
                        "settings.voice_enabled"
                        if voice_enabled
                        else "settings.voice_disabled"
                    ),
                    (
                        "Voice features enabled."
                        if voice_enabled
                        else "Voice features disabled."
                    ),
                ),
                "success",
            )

        st.caption(
            _text(
                "settings.voice_permission_note",
                "Voice functionality also depends on browser "
                "microphone permission.",
            )
        )


# ==========================================================
# Feature Status
# ==========================================================

def _format_feature_name(name: str) -> str:
    """Convert a feature key into a readable name."""

    return name.replace("_", " ").title()


def _render_feature_status() -> None:
    """Render the availability of configured features."""

    with st.container(border=True):
        st.markdown(
            "### 🧩 "
            + _text(
                "settings.feature_availability",
                "Feature Availability",
            )
        )

        for feature, enabled in SUPPORTED_FEATURES.items():
            status = (
                _text(
                    "settings.available",
                    "✅ Available",
                )
                if enabled
                else _text(
                    "settings.coming_soon",
                    "🕒 Coming Soon",
                )
            )

            name_column, status_column = st.columns(
                [2, 1],
                vertical_alignment="center",
            )

            with name_column:
                st.write(
                    _text(
                        f"features.{feature}",
                        _format_feature_name(feature),
                    )
                )

            with status_column:
                st.caption(status)


# ==========================================================
# Local Data
# ==========================================================

def _render_data_settings() -> None:
    """Render controls for clearing workflow data."""

    with st.container(border=True):
        st.markdown(
            "### 🗂️ "
            + _text(
                "settings.local_data",
                "Local Data",
            )
        )

        st.write(
            _text(
                "settings.local_data_description",
                "Clear temporary Search or Diagnostic Mode data "
                "stored in the current browser session.",
            )
        )

        search_column, diagnostic_column = st.columns(2)

        with search_column:
            if st.button(
                _text(
                    "settings.clear_search",
                    "Clear Search Data",
                ),
                use_container_width=True,
                key="settings_clear_search",
            ):
                reset_search()
                notify(
                    _text(
                        "settings.search_cleared",
                        "Search data cleared successfully.",
                    ),
                    "success",
                )
                st.rerun()

        with diagnostic_column:
            if st.button(
                _text(
                    "settings.clear_diagnostic",
                    "Clear Diagnostic Data",
                ),
                use_container_width=True,
                key="settings_clear_diagnostic",
            ):
                reset_diagnostic()
                notify(
                    _text(
                        "settings.diagnostic_cleared",
                        "Diagnostic data cleared successfully.",
                    ),
                    "success",
                )
                st.rerun()

        st.caption(
            _text(
                "settings.local_data_note",
                "These actions do not delete records already saved "
                "to the backend.",
            )
        )


# ==========================================================
# Account
# ==========================================================

def _render_account_settings() -> None:
    """Render account-session controls."""

    with st.container(border=True):
        st.markdown(
            "### 🔐 "
            + _text(
                "settings.account_session",
                "Account Session",
            )
        )

        st.write(
            _text(
                "settings.logout_description",
                "Logging out clears authentication and temporary "
                "session data from this browser.",
            )
        )

        if st.button(
            "🚪 "
            + _text(
                "settings.logout",
                "Logout",
            ),
            type="primary",
            use_container_width=True,
            key="settings_logout",
        ):
            logout_user()
            st.rerun()


# ==========================================================
# Application Information
# ==========================================================

def _render_application_information() -> None:
    """Render application version information."""

    with st.container(border=True):
        st.markdown(
            "### ℹ️ "
            + _text(
                "settings.application_information",
                "Application Information",
            )
        )

        st.write(
            f"**{_text('settings.application', 'Application')}:** "
            "Aloo Sahayak 2.0"
        )
        st.write(
            f"**{_text('settings.version', 'Version')}:** "
            f"{APP_VERSION}"
        )
        st.write(
            f"**{_text('settings.purpose', 'Purpose')}:** "
            + _text(
                "settings.application_purpose",
                "AI-powered potato disease and pest management",
            )
        )

        st.caption(
            _text(
                "settings.diagnostic_disclaimer",
                "Diagnostic results are decision-support information "
                "and do not replace advice from a qualified agricultural "
                "expert.",
            )
        )


# ==========================================================
# Settings Page
# ==========================================================

def render_page() -> None:
    """Render the complete Settings page."""

    _render_header()

    st.divider()

    preference_column, accessibility_column = st.columns(
        2,
        gap="large",
    )

    with preference_column:
        _render_appearance_settings()
        _render_language_settings()

    with accessibility_column:
        _render_accessibility_settings()
        _render_feature_status()

    st.divider()

    data_column, account_column = st.columns(
        2,
        gap="large",
    )

    with data_column:
        _render_data_settings()

    with account_column:
        _render_account_settings()
        _render_application_information()
