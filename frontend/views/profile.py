"""
=========================================================
Aloo Sahayak 2.0
Profile Page
=========================================================

Displays and updates the authenticated user's profile.

Multilingual support:
- Profile labels, form controls, validation messages and
  notifications use the central frontend i18n utility.
- Backend payload keys and session-state keys remain unchanged.
- Existing profile API flow and authentication behavior are preserved.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import re
from pathlib import Path
from typing import Any

import streamlit as st

from services.api import (
    APIError,
    api_put,
    get_response_data,
)
from utils.constants import (
    AUTH_ENDPOINTS,
    DEFAULT_AVATAR,
    DEVELOPER,
    SESSION_KEYS,
)
from utils.helpers import notify, render_html
from utils.i18n import t
from utils.session import get_current_user


# ==========================================================
# Project Paths
# ==========================================================

FRONTEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_AVATAR_PATH = FRONTEND_DIR / DEFAULT_AVATAR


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
# Validation
# ==========================================================

def _is_valid_email(email: str) -> bool:
    """Return whether an email has a valid format."""

    pattern = (
        r"^[A-Za-z0-9._%+-]+"
        r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
    )

    return bool(
        re.fullmatch(
            pattern,
            email.strip(),
        )
    )


# ==========================================================
# Profile Storage
# ==========================================================

def _update_session_profile(
    username: str,
    email: str,
    user_id=None,
) -> None:
    """Update basic profile information in the session."""

    st.session_state[
        SESSION_KEYS["username"]
    ] = username

    st.session_state[
        SESSION_KEYS["email"]
    ] = email

    if user_id is not None:
        st.session_state[
            SESSION_KEYS["user_id"]
        ] = user_id


# ==========================================================
# API Update
# ==========================================================

def _update_profile(
    full_name: str,
    email: str,
) -> dict[str, Any]:
    """Send updated profile information to the backend."""

    response = api_put(
        AUTH_ENDPOINTS["profile"],
        json_data={
            "full_name": full_name.strip(),
            "email": email.strip().lower(),
        },
        authenticated=True,
    )

    if response.status_code == 204:
        return {
            "full_name": full_name.strip(),
            "email": email.strip().lower(),
        }

    data = get_response_data(response)

    if not isinstance(data, dict):
        raise APIError(
            _text(
                "profile.invalid_response",
                "The profile service returned an invalid response.",
            )
        )

    return data


# ==========================================================
# Profile Header
# ==========================================================

def _render_avatar() -> None:
    """Render the user's default profile image."""

    if DEFAULT_AVATAR_PATH.is_file():
        st.image(
            str(DEFAULT_AVATAR_PATH),
            width=140,
        )
        return

    render_html(
        """
        <div
            style="
                width:130px;
                height:130px;
                margin:auto;
                border-radius:50%;
                display:flex;
                align-items:center;
                justify-content:center;
                font-size:4rem;
                background:rgba(128, 128, 128, 0.12);
            "
        >
            👤
        </div>
        """
    )


def _render_profile_header(
    user: dict[str, Any],
) -> None:
    """Render profile identity information."""

    username = user.get("username") or _text(
        "profile.farmer",
        "Farmer",
    )
    email = user.get("email") or _text(
        "common.not_available",
        "Not Available",
    )

    avatar_column, identity_column = st.columns(
        [1, 3],
        gap="large",
        vertical_alignment="center",
    )

    with avatar_column:
        _render_avatar()

    with identity_column:
        st.markdown(f"# {username}")
        st.write(email)
        st.caption(
            f"{_text('profile.farmer', 'Farmer')} • {DEVELOPER}"
        )


# ==========================================================
# Account Information
# ==========================================================

def _render_account_information(
    user: dict[str, Any],
) -> None:
    """Render non-editable account information."""

    with st.container(border=True):
        st.markdown(
            "### 👤 "
            + _text(
                "profile.account_information",
                "Account Information",
            )
        )

        user_id = user.get("user_id")

        if user_id is not None:
            st.write(
                f"**{_text('profile.user_id', 'User ID')}:** {user_id}"
            )

        st.write(
            f"**{_text('profile.account_type', 'Account Type')}:** "
            f"{_text('profile.farmer', 'Farmer')}"
        )
        st.write(
            f"**{_text('profile.organization', 'Organization')}:** "
            f"{DEVELOPER}"
        )
        st.write(
            f"**{_text('profile.account_status', 'Account Status')}:** "
            f"{_text('profile.active', 'Active')}"
        )


# ==========================================================
# Edit Profile
# ==========================================================

def _render_edit_profile(
    user: dict[str, Any],
) -> None:
    """Render and process the profile edit form."""

    with st.container(border=True):
        st.markdown(
            "### ✏️ "
            + _text(
                "profile.edit_profile",
                "Edit Profile",
            )
        )

        with st.form(
            "profile_edit_form",
            clear_on_submit=False,
            border=False,
        ):
            full_name = st.text_input(
                _text(
                    "profile.full_name",
                    "Full Name",
                ),
                value=user.get("username") or "",
                placeholder=_text(
                    "profile.enter_full_name",
                    "Enter your full name",
                ),
            )

            email = st.text_input(
                _text(
                    "profile.email_address",
                    "Email Address",
                ),
                value=user.get("email") or "",
                placeholder=_text(
                    "profile.email_placeholder",
                    "farmer@example.com",
                ),
            )

            submitted = st.form_submit_button(
                _text(
                    "profile.save_changes",
                    "Save Changes",
                ),
                type="primary",
                use_container_width=True,
            )

    if not submitted:
        return

    clean_name = full_name.strip()
    clean_email = email.strip().lower()

    if len(clean_name) < 2:
        notify(
            _text(
                "profile.name_min_length",
                "Full name must contain at least 2 characters.",
            ),
            "warning",
        )
        return

    if not _is_valid_email(clean_email):
        notify(
            _text(
                "profile.invalid_email",
                "Please enter a valid email address.",
            ),
            "warning",
        )
        return

    try:
        with st.spinner(
            _text(
                "profile.updating",
                "Updating your profile...",
            )
        ):
            updated_profile = _update_profile(
                full_name=clean_name,
                email=clean_email,
            )

    except (APIError, ValueError) as error:
        notify(str(error), "error")
        return

    profile_data = updated_profile.get(
        "user",
        updated_profile,
    )

    if not isinstance(profile_data, dict):
        profile_data = {}

    updated_name = (
        profile_data.get("username")
        or profile_data.get("full_name")
        or clean_name
    )

    updated_email = (
        profile_data.get("email")
        or clean_email
    )

    updated_user_id = (
        profile_data.get("user_id")
        or profile_data.get("id")
        or user.get("user_id")
    )

    _update_session_profile(
        username=updated_name,
        email=updated_email,
        user_id=updated_user_id,
    )

    notify(
        _text(
            "profile.updated_success",
            "Profile updated successfully.",
        ),
        "success",
    )

    st.rerun()


# ==========================================================
# Profile Page
# ==========================================================

def render_page() -> None:
    """Render the complete Profile page."""

    user = get_current_user()

    _render_profile_header(user)

    st.divider()

    information_column, edit_column = st.columns(
        [1, 1.5],
        gap="large",
    )

    with information_column:
        _render_account_information(user)

    with edit_column:
        _render_edit_profile(user)
