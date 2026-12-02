
"""
=========================================================
Aloo Sahayak 2.0
Sidebar Navigation and Controls
=========================================================

Responsibilities:
- Display authenticated user information
- Provide Home navigation
- Provide Disease Diagnosis navigation
- Start a new conversation safely
- Preserve saved chat history and diagnosis records
- Refresh the current page without clearing session state
- Provide Chat History navigation
- Provide multilingual language selection
- Manage voice preference
- Provide Settings navigation
- Handle logout

Important:
- New Chat clears only active Search and Diagnostic state.
- Saved chat history is not deleted.
- Previously saved backend conversations are not deleted.
- Authentication, language, theme and voice preferences
  are preserved when starting a new chat.
=========================================================
"""

from __future__ import annotations

from html import escape
from typing import Optional

import streamlit as st

# ==========================================================
# COMPONENTS
# ==========================================================

from components.language_selector import render_language_selector

# ==========================================================
# CONSTANTS
# ==========================================================

from utils.constants import PAGES

# ==========================================================
# HELPERS
# ==========================================================

from utils.helpers import render_html

# ==========================================================
# INTERNATIONALIZATION
# ==========================================================

from utils.i18n import t

# ==========================================================
# SESSION MANAGEMENT
# ==========================================================

from utils.session import (
    enable_voice,
    get_current_page,
    get_current_user,
    is_voice_enabled,
    logout_user,
    navigate,
    reset_diagnostic,
    reset_search,
)


# ==========================================================
# TRANSLATION HELPER
# ==========================================================

def _tr(key: str, default: str) -> str:
    """
    Return a translated UI string.

    The default value is used when a translation
    is not available in the selected locale.
    """

    return t(key, default=default)


# ==========================================================
# NAVIGATION
# ==========================================================

def _go_to_page(page: str) -> None:
    """
    Navigate to the requested page.

    Existing session state is preserved.
    """

    navigate(page)
    st.rerun()


def _render_navigation_button(
    label: str,
    page: str,
    key: str,
) -> None:
    """
    Render a navigation button.

    The current page is highlighted and disabled
    to prevent unnecessary navigation.
    """

    current = get_current_page() == page

    if st.button(
        label,
        key=key,
        type="primary" if current else "secondary",
        use_container_width=True,
        disabled=current,
    ):
        _go_to_page(page)


# ==========================================================
# USER INFORMATION
# ==========================================================

def render_sidebar_user(
    role: Optional[str] = None,
    organization: Optional[str] = None,
) -> None:
    """
    Display the currently authenticated user.

    Role and organization are optional because the current
    session getter does not guarantee that these fields
    are available for every account type.
    """

    user = get_current_user() or {}

    username = (
        user.get("username")
        or _tr("common.farmer", "Farmer")
    )

    safe_username = escape(str(username))

    user_details = ""

    if role:
        user_details += (
            '<div style="font-size:.85rem;'
            'opacity:.75;margin-top:.2rem;">'
            f'{escape(str(role))}'
            '</div>'
        )

    if organization:
        user_details += (
            '<div style="font-size:.8rem;'
            'opacity:.65;margin-top:.15rem;">'
            f'{escape(str(organization))}'
            '</div>'
        )

    render_html(
        f"""
        <div
            class="sidebar-user-card"
            style="
                padding:1rem;
                border-radius:.75rem;
                margin-bottom:.5rem;
                text-align:center;
            "
        >
            <div style="font-size:2rem;">
                👤
            </div>

            <div
                style="
                    font-size:1.1rem;
                    font-weight:700;
                    margin-top:.25rem;
                    overflow-wrap:anywhere;
                "
            >
                {safe_username}
            </div>

            {user_details}
        </div>
        """
    )


# ==========================================================
# PRIMARY NAVIGATION
# ==========================================================

def render_primary_navigation() -> None:
    """
    Render the main application navigation.

    Pages:
    - Home
    - Disease Diagnosis
    """

    # ------------------------------------------------------
    # HOME
    # ------------------------------------------------------

    _render_navigation_button(
        label=(
            "🏠 "
            + _tr("navigation.home", "Home")
        ),
        page=PAGES["home"],
        key="sidebar_home",
    )

    # ------------------------------------------------------
    # DISEASE DIAGNOSIS
    # ------------------------------------------------------

    _render_navigation_button(
        label=(
            "🩺 "
            + _tr(
                "navigation.disease_diagnosis",
                "Disease Diagnosis",
            )
        ),
        page=PAGES["diagnostic"],
        key="sidebar_disease_diagnosis",
    )


# ==========================================================
# NEW CHAT
# ==========================================================

def _start_new_chat() -> None:
    """
    Start a fresh disease-diagnosis session.

    Clears:
    - Active diagnostic workflow state
    - Legacy Search Mode state, if present

    Preserves:
    - Saved chat history
    - Previously persisted conversations
    - Previously saved backend diagnosis records
    - User authentication
    - Language preference
    - Theme preference
    - Voice preference

    No database deletion is performed here.
    """

    # ------------------------------------------------------
    # RESET LEGACY SEARCH STATE
    # ------------------------------------------------------

    # Kept for backward compatibility with older sessions.
    reset_search()

    # ------------------------------------------------------
    # RESET ACTIVE DIAGNOSTIC STATE
    # ------------------------------------------------------

    reset_diagnostic()

    # ------------------------------------------------------
    # NAVIGATE TO DISEASE DIAGNOSIS
    # ------------------------------------------------------

    navigate(PAGES["diagnostic"])

    st.rerun()


def render_chat_actions() -> None:
    """
    Render New Diagnosis, Refresh and Chat History controls.
    """

    # ------------------------------------------------------
    # NEW CHAT
    # ------------------------------------------------------

    if st.button(
        "➕ "
        + _tr("navigation.new_chat", "New Diagnosis"),
        key="sidebar_new_chat",
        type="primary",
        use_container_width=True,
    ):
        _start_new_chat()

    # ------------------------------------------------------
    # REFRESH
    # ------------------------------------------------------

    if st.button(
        "🔄 "
        + _tr("navigation.refresh", "Refresh"),
        key="sidebar_refresh",
        use_container_width=True,
    ):
        # st.rerun() does not clear the session.
        st.rerun()

    # ------------------------------------------------------
    # CHAT HISTORY
    # ------------------------------------------------------

    _render_navigation_button(
        label=(
            "📜 "
            + _tr("navigation.chat_history", "Chat History")
        ),
        page=PAGES["history"],
        key="sidebar_history",
    )


# ==========================================================
# LANGUAGE SELECTOR
# ==========================================================

def render_sidebar_language() -> None:
    """
    Render the existing reusable language selector.

    Language changes are handled by the existing
    language_selector component.
    """

    st.markdown(
        "#### 🌐 "
        + _tr("language.language", "Language")
    )

    render_language_selector(location="sidebar")


# ==========================================================
# VOICE CONTROL
# ==========================================================

def render_voice_control() -> None:
    """
    Render the voice preference toggle.

    The selected preference is stored through
    the existing enable_voice() session helper.
    """

    current = is_voice_enabled()

    selected = st.toggle(
        "🎤 "
        + _tr("navigation.voice", "Voice"),
        value=current,
        key="sidebar_voice_toggle",
        help=_tr(
            "navigation.voice_help",
            "Enable or disable voice features.",
        ),
    )

    if selected != current:
        enable_voice(selected)


# ==========================================================
# SETTINGS NAVIGATION
# ==========================================================

def render_settings_navigation() -> None:
    """
    Render the Settings navigation button.
    """

    _render_navigation_button(
        label=(
            "⚙️ "
            + _tr("navigation.settings", "Settings")
        ),
        page=PAGES["settings"],
        key="sidebar_settings",
    )


# ==========================================================
# LOGOUT
# ==========================================================

def render_logout_button() -> None:
    """
    Render logout control.

    logout_user() clears the authenticated session
    and restores the application's default state.
    """

    if st.button(
        "🚪 "
        + _tr("navigation.logout", "Log Out"),
        key="sidebar_logout",
        type="primary",
        use_container_width=True,
    ):
        logout_user()
        st.rerun()


# ==========================================================
# MAIN SIDEBAR
# ==========================================================

def render_sidebar(
    role: Optional[str] = None,
    organization: Optional[str] = None,
) -> None:
    """
    Render the complete application sidebar.

    Sections:
    1. Navigation heading
    2. User information
    3. Primary navigation
    4. Chat actions
    5. Language selection
    6. Voice preference
    7. Settings
    8. Logout
    """

    with st.sidebar:

        # --------------------------------------------------
        # SIDEBAR HEADING
        # --------------------------------------------------

        st.markdown(
            "### ☰ "
            + _tr("navigation.navigation", "Navigation")
        )

        # --------------------------------------------------
        # USER INFORMATION
        # --------------------------------------------------

        render_sidebar_user(
            role=role,
            organization=organization,
        )

        st.divider()

        # --------------------------------------------------
        # PRIMARY NAVIGATION
        # --------------------------------------------------

        render_primary_navigation()

        st.divider()

        # --------------------------------------------------
        # CHAT ACTIONS
        # --------------------------------------------------

        render_chat_actions()

        st.divider()

        # --------------------------------------------------
        # LANGUAGE
        # --------------------------------------------------

        render_sidebar_language()

        # --------------------------------------------------
        # VOICE
        # --------------------------------------------------

        render_voice_control()

        # --------------------------------------------------
        # SETTINGS
        # --------------------------------------------------

        render_settings_navigation()

        st.divider()

        # --------------------------------------------------
        # LOGOUT
        # --------------------------------------------------

        render_logout_button()


# ==========================================================
# PUBLIC EXPORTS
# ==========================================================

__all__ = [
    "render_sidebar",
    "render_sidebar_user",
    "render_primary_navigation",
    "render_chat_actions",
    "render_sidebar_language",
    "render_voice_control",
    "render_settings_navigation",
    "render_logout_button",
]
