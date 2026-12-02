"""
=========================================================
Aloo Sahayak 2.0
Navigation Bar Component
=========================================================

Responsibilities:
- Application logo and identity
- Global language selection
- Theme toggle
- Notifications
- User profile
- Responsive navbar layout
- Multilingual labels using utils.i18n
=========================================================
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Callable, List, Tuple

import streamlit as st

from components.language_selector import render_language_selector
from components.notification import render_notifications
from components.profile_card import render_profile_card
from components.theme_toggle import render_theme_toggle

from utils.constants import APP_NAME, APP_SUBTITLE, DEFAULT_LOGO
from utils.helpers import render_html
from utils.i18n import t


# ==========================================================
# PROJECT PATHS AND LOGO RESOLUTION
# ==========================================================

# This file is expected at: frontend/components/navbar.py
FRONTEND_DIR = Path(__file__).resolve().parent.parent

# The screenshot confirms the actual logo location:
# frontend/assets/logo/logo.png
#
# Keep DEFAULT_LOGO as a backward-compatible fallback, but
# prefer the confirmed location first.
def _resolve_logo_path() -> Path | None:
    candidates: List[Path] = [
        FRONTEND_DIR / "assets" / "logo" / "logo.png",
        FRONTEND_DIR / "assets" / "images" / "aloo_sahayak_logo.png",
    ]

    configured_logo = Path(str(DEFAULT_LOGO))
    if configured_logo.is_absolute():
        candidates.append(configured_logo)
    else:
        candidates.append(FRONTEND_DIR / configured_logo)

    # Also support a project-root-relative configured path.
    project_root = FRONTEND_DIR.parent
    if not configured_logo.is_absolute():
        candidates.append(project_root / configured_logo)

    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except (OSError, TypeError, ValueError):
            continue

    return None


LOGO_PATH = _resolve_logo_path()


# ==========================================================
# RESPONSIVE NAVBAR CSS
# ==========================================================

def _render_navbar_styles() -> None:
    """Apply styles scoped to the navbar container."""

    render_html(
        """
        <style>
        .st-key-aloo-sahayak-navbar {
            width: 100%;
            max-width: 100%;
        }

        .st-key-aloo-sahayak-navbar
        [data-testid="stHorizontalBlock"] {
            align-items: center;
            gap: 0.8rem;
        }

        .st-key-aloo-sahayak-navbar
        [data-testid="column"] {
            min-width: 0;
        }

        /* Application identity */
        .st-key-aloo-sahayak-navbar .navbar-title-container {
            display: flex;
            flex-direction: column;
            justify-content: center;
            min-width: 0;
            gap: 0.2rem;
        }

        .st-key-aloo-sahayak-navbar .navbar-title {
            font-size: clamp(1.25rem, 1.8vw, 1.75rem) !important;
            font-weight: 750 !important;
            line-height: 1.2 !important;
            margin: 0 !important;
            overflow-wrap: normal;
        }

        .st-key-aloo-sahayak-navbar .navbar-subtitle {
            font-size: clamp(0.72rem, 0.95vw, 0.88rem) !important;
            line-height: 1.35 !important;
            opacity: 0.75;
            margin: 0 !important;
            overflow-wrap: normal;
        }

        /* Logo alignment */
        .st-key-aloo-sahayak-navbar .navbar-logo-fallback {
            width: 76px;
            min-width: 76px;
            height: 76px;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
        }

        .st-key-aloo-sahayak-navbar .navbar-logo-fallback img {
            width: 100%;
            height: 100%;
            object-fit: contain;
        }

        /* Avoid narrow control columns and vertical wrapping */
        .st-key-aloo-sahayak-navbar [data-testid="stSelectbox"],
        .st-key-aloo-sahayak-navbar [data-testid="stPopover"],
        .st-key-aloo-sahayak-navbar [data-testid="stToggle"] {
            min-width: 0;
        }

        .st-key-aloo-sahayak-navbar [data-testid="stToggle"] label {
            white-space: nowrap;
            overflow-wrap: normal;
        }

        .st-key-aloo-sahayak-navbar [data-testid="stButton"] {
            width: 100%;
        }

        /* Tablet */
        @media screen and (max-width: 1100px) {
            .st-key-aloo-sahayak-navbar
            [data-testid="stHorizontalBlock"] {
                gap: 0.45rem;
            }

            .st-key-aloo-sahayak-navbar .navbar-title {
                font-size: 1.2rem !important;
            }

            .st-key-aloo-sahayak-navbar .navbar-logo-fallback {
                width: 60px;
                min-width: 60px;
                height: 60px;
            }
        }

        /* Mobile */
        @media screen and (max-width: 768px) {
            .st-key-aloo-sahayak-navbar
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap;
                gap: 0.6rem;
            }

            .st-key-aloo-sahayak-navbar
            [data-testid="column"] {
                min-width: min(100%, 125px);
            }

            .st-key-aloo-sahayak-navbar .navbar-title {
                font-size: 1.15rem !important;
            }

            .st-key-aloo-sahayak-navbar .navbar-subtitle {
                font-size: 0.75rem !important;
            }
        }
        </style>
        """
    )


# ==========================================================
# LOGO
# ==========================================================

def render_logo(width: int = 72) -> None:
    """Render the application logo, with a safe fallback."""

    logo_path = LOGO_PATH or _resolve_logo_path()

    if logo_path is not None and logo_path.is_file():
        st.image(
            str(logo_path),
            width=width,
            output_format="PNG",
        )
        return

    # Keep a visible fallback rather than rendering a broken image.
    render_html(
        f"""
        <div class="navbar-logo-fallback"
             style="font-size:42px;line-height:1;text-align:center;">
            🥔
        </div>
        """
    )


# ==========================================================
# APPLICATION TITLE
# ==========================================================

def render_title() -> None:
    """Render the translated application name and subtitle."""

    application_name = t("app.name", default=APP_NAME)
    application_subtitle = t("app.subtitle", default=APP_SUBTITLE)

    safe_name = escape(str(application_name))
    safe_subtitle = escape(str(application_subtitle))

    render_html(
        f"""
        <div class="navbar-title-container">
            <div class="navbar-title">{safe_name}</div>
            <div class="navbar-subtitle">{safe_subtitle}</div>
        </div>
        """
    )


# ==========================================================
# LEFT SECTION
# ==========================================================

def render_left_section() -> None:
    """Render logo and application identity."""

    logo_column, title_column = st.columns(
        [1, 5.8],
        gap="small",
        vertical_alignment="center",
    )

    with logo_column:
        render_logo()

    with title_column:
        render_title()


# ==========================================================
# LANGUAGE SECTION
# ==========================================================

def render_language_section() -> None:
    render_language_selector(location="navbar")


# ==========================================================
# THEME SECTION
# ==========================================================

def render_theme_section() -> None:
    render_theme_toggle(key="navbar_theme_toggle")


# ==========================================================
# NOTIFICATION SECTION
# ==========================================================

def render_notification_section() -> None:
    render_notifications()


# ==========================================================
# PROFILE SECTION
# ==========================================================

def render_profile_section() -> None:
    render_profile_card()


# ==========================================================
# RIGHT SECTION
# ==========================================================

def render_right_section(
    show_language: bool = True,
    show_theme: bool = True,
    show_notifications: bool = True,
    show_profile: bool = True,
) -> None:
    """Render enabled navbar controls with usable column widths."""

    controls: List[Tuple[Callable, float]] = []

    if show_language:
        controls.append((render_language_section, 2.35))

    if show_theme:
        controls.append((render_theme_section, 1.55))

    if show_notifications:
        controls.append((render_notification_section, 0.95))

    if show_profile:
        controls.append((render_profile_section, 1.75))

    if not controls:
        return

    columns = st.columns(
        [width for _, width in controls],
        gap="small",
        vertical_alignment="center",
    )

    for column, (control, _) in zip(columns, controls):
        with column:
            control()


# ==========================================================
# COMPLETE NAVBAR
# ==========================================================

def render_navbar(
    show_language: bool = True,
    show_theme: bool = True,
    show_notifications: bool = True,
    show_profile: bool = True,
    show_divider: bool = True,
) -> None:
    """Render the complete responsive application navbar."""

    with st.container(key="aloo-sahayak-navbar"):
        _render_navbar_styles()

        # Give the controls side more room. Previously [5, 5]
        # left the theme toggle too narrow and caused wrapping.
        left_column, right_column = st.columns(
            [5, 7],
            gap="medium",
            vertical_alignment="center",
        )

        with left_column:
            render_left_section()

        with right_column:
            render_right_section(
                show_language=show_language,
                show_theme=show_theme,
                show_notifications=show_notifications,
                show_profile=show_profile,
            )

    if show_divider:
        st.divider()


# ==========================================================
# EXPORTS
# ==========================================================

__all__ = [
    "render_navbar",
    "render_logo",
    "render_title",
    "render_left_section",
    "render_right_section",
    "render_language_section",
    "render_theme_section",
    "render_notification_section",
    "render_profile_section",
]
