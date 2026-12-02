
"""
Aloo Sahayak 2.0 — Streamlit theme manager.

Loads:
    1. Shared theme styles
    2. Responsive styles
    3. Selected light or dark theme

The selected theme is read from Streamlit session state
on every application rerun.
"""

from pathlib import Path
import streamlit as st

from utils.constants import (
    DEFAULT_ICON,
    DEFAULT_PAGE_TITLE,
    DEFAULT_THEME,
    SESSION_KEYS,
)


# ==========================================================
# PROJECT PATHS
# ==========================================================

FRONTEND_DIR = Path(__file__).resolve().parent.parent
STYLE_DIR = FRONTEND_DIR / "styles"


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

def configure_page() -> None:
    """
    Configure Streamlit before rendering any UI elements.
    """

    st.set_page_config(
        page_title=DEFAULT_PAGE_TITLE,
        page_icon=DEFAULT_ICON,
        layout="wide",
        initial_sidebar_state="expanded",
    )


# ==========================================================
# CSS LOADER
# ==========================================================

def load_css(filename: str) -> bool:
    """
    Load a stylesheet safely.

    Returns:
        True  - stylesheet loaded
        False - file missing or unreadable
    """

    css_file = (STYLE_DIR / filename).resolve()

    # Prevent paths outside the styles directory.
    if STYLE_DIR.resolve() not in css_file.parents:
        return False

    if not css_file.is_file():
        return False

    try:
        css = css_file.read_text(encoding="utf-8")

    except OSError:
        return False

    if not css.strip():
        return False

    st.markdown(
        f"<style>\n{css}\n</style>",
        unsafe_allow_html=True,
    )

    return True


# ==========================================================
# THEME VALUE
# ==========================================================

def get_current_theme() -> str:
    """
    Return the normalized active theme.

    Supported values:
        Light
        Dark
    """

    theme_key = SESSION_KEYS.get("theme", "theme")

    selected_theme = st.session_state.get(
        theme_key,
        DEFAULT_THEME,
    )

    normalized = str(selected_theme).strip().casefold()

    if normalized == "dark":
        return "dark"

    return "light"


# ==========================================================
# APPLY THEME
# ==========================================================

def apply_theme() -> None:
    """
    Load shared, responsive and selected theme styles.

    CSS order is intentional:
        1. theme.css
        2. responsive.css
        3. dark.css or light.css

    Theme-specific colors therefore take precedence over
    shared layout styles.
    """

    # Shared layout, typography and accessibility.
    load_css("theme.css")

    # Responsive and mobile layout.
    load_css("responsive.css")

    # Backward compatibility:
    # Load mobile.css only if responsive.css is unavailable.
    responsive_file = STYLE_DIR / "responsive.css"

    if not responsive_file.is_file():
        load_css("mobile.css")

    # Selected color theme.
    active_theme = get_current_theme()

    if active_theme == "dark":
        load_css("dark.css")
    else:
        load_css("light.css")


# ==========================================================
# INITIALIZE THEME
# ==========================================================

def initialize_theme() -> None:
    """
    Initialize the active theme.

    This function is safe to call on every Streamlit rerun.
    """

    theme_key = SESSION_KEYS.get("theme", "theme")

    if theme_key not in st.session_state:
        st.session_state[theme_key] = DEFAULT_THEME

    apply_theme()


# ==========================================================
# EXPORTS
# ==========================================================

__all__ = [
    "configure_page",
    "load_css",
    "get_current_theme",
    "apply_theme",
    "initialize_theme",
]
