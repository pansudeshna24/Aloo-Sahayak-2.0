"""
=========================================================
Aloo Sahayak 2.0
Footer Component
=========================================================

Reusable footer displayed across all pages.

Author: Sudeshna Pan
=========================================================
"""

import streamlit as st

from utils.constants import (
    APP_VERSION,
    FOOTER_TEXT,
)
from utils.helpers import render_html


# ==========================================================
# Render Footer
# ==========================================================

def render_footer() -> None:
    """Display the application footer."""

    st.divider()

    render_html(
        f"""
        <div
            class="app-footer"
            style="
                width:100%;
                text-align:center;
                color:#7f8c8d;
                font-size:14px;
                padding-top:8px;
                padding-bottom:10px;
            "
        >
            <strong>{FOOTER_TEXT}</strong>
            <br>
            Version {APP_VERSION}
        </div>
        """
    )