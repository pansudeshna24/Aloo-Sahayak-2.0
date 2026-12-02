
"""
=========================================================
Aloo Sahayak 2.0
Theme Toggle Component
=========================================================

Reusable compact Light/Dark theme toggle.

Responsibilities:
- Display the Light/Dark theme toggle.
- Read the current theme from session state.
- Update the theme when the user changes the toggle.
- Keep the theme preference synchronized.
- Support multilingual UI labels.
- Preserve compatibility with the existing navbar.

Author: Sudeshna Pan
=========================================================
"""

from __future__ import annotations

import streamlit as st

from utils.session import (
    get_theme,
    set_session_value,
)

from utils.i18n import t


# ==========================================================
# THEME CONFIGURATION
# ==========================================================

THEME_DARK = "Dark"
THEME_LIGHT = "Light"

DEFAULT_WIDGET_KEY = "theme_toggle"


# ==========================================================
# TRANSLATION HELPER
# ==========================================================

def _translate(key: str, default: str) -> str:
    """
    Return a translated string.

    Uses the supplied default when the translation
    is unavailable in the selected locale.
    """

    return t(
        key,
        default=default,
    )


# ==========================================================
# THEME CHANGE CALLBACK
# ==========================================================

def _handle_theme_change(
    key: str = DEFAULT_WIDGET_KEY,
) -> None:
    """
    Apply the selected theme to application session state.

    The callback reads the actual value selected by the
    Streamlit toggle instead of blindly reversing the theme.

    This keeps the widget and session preference synchronized.
    """

    is_dark_mode = bool(
        st.session_state.get(
            key,
            False,
        )
    )

    selected_theme = (
        THEME_DARK
        if is_dark_mode
        else THEME_LIGHT
    )

    set_session_value(
        "theme",
        selected_theme,
    )


# ==========================================================
# RENDER THEME TOGGLE
# ==========================================================

def render_theme_toggle(
    key: str = DEFAULT_WIDGET_KEY,
) -> str:
    """
    Render a compact Light/Dark theme toggle.

    Parameters
    ----------
    key:
        Unique Streamlit widget key.

    Returns
    -------
    str:
        Current theme ("Light" or "Dark").

    Notes
    -----
    - Uses the existing get_theme() session helper.
    - Uses the existing set_session_value() helper.
    - Does not clear other session preferences.
    - Supports multiple instances with different widget keys.
    """

    # ------------------------------------------------------
    # READ CURRENT THEME
    # ------------------------------------------------------

    current_theme = get_theme()

    is_dark_mode = (
        str(current_theme).strip().casefold()
        == THEME_DARK.casefold()
    )

    # ------------------------------------------------------
    # TRANSLATED LABEL
    # ------------------------------------------------------

    toggle_label = (
        "🌙 "
        + _translate(
            "navbar.dark_mode",
            "Dark mode",
        )
    )

    toggle_help = _translate(
        "navbar.theme_help",
        "Switch between Light and Dark appearance.",
    )

    # ------------------------------------------------------
    # SYNCHRONIZE WIDGET STATE
    # ------------------------------------------------------

    # Set the widget's initial/current value before
    # creating the widget. This also handles theme changes
    # made elsewhere in the application.
    st.session_state[key] = is_dark_mode

    # ------------------------------------------------------
    # RENDER TOGGLE
    # ------------------------------------------------------

    st.toggle(
        label=toggle_label,
        key=key,
        help=toggle_help,
        on_change=_handle_theme_change,
        args=(key,),
    )

    # ------------------------------------------------------
    # RETURN UPDATED THEME
    # ------------------------------------------------------

    return get_theme()


# ==========================================================
# PUBLIC EXPORTS
# ==========================================================

__all__ = [
    "render_theme_toggle",
]
