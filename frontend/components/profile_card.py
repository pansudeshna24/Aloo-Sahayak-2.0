"""
=========================================================
Aloo Sahayak 2.0
Profile Card Component
=========================================================

Displays logged-in farmer information.

Author: Sudeshna Pan
=========================================================
"""

import streamlit as st

from utils.constants import PAGES
from utils.session import (
    get_current_user,
    logout_user,
    navigate,
)


# ==========================================================
# Render Profile Card
# ==========================================================

def render_profile_card() -> None:
    """Display the current user's profile popover."""

    user = get_current_user()

    username = user.get("username") or "Farmer"
    email = user.get("email") or "Not Available"

    with st.popover(f"👤 {username}"):
        st.markdown("### 👤 Farmer Profile")
        st.divider()

        st.write(f"**Name:** {username}")
        st.write(f"**Email:** {email}")

        st.divider()

        if st.button(
            "👤 View Profile",
            use_container_width=True,
            key="profile_button",
        ):
            navigate(PAGES["profile"])
            st.rerun()

        if st.button(
            "⚙️ Settings",
            use_container_width=True,
            key="settings_button",
        ):
            navigate(PAGES["settings"])
            st.rerun()

        st.divider()

        if st.button(
            "🚪 Logout",
            type="primary",
            use_container_width=True,
            key="logout_button",
        ):
            logout_user()
            st.rerun()