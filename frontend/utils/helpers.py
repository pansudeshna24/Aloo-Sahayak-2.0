"""
=========================================================
Aloo Sahayak 2.0
Helper Functions
=========================================================

Common utility functions used across the frontend.

Author: Sudeshna Pan
=========================================================
"""

import base64
import json
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st

from utils.constants import API_BASE_URL


# ======================================================
# API URL
# ======================================================

def build_api_url(endpoint: str) -> str:
    """Build a complete backend API URL."""

    return (
        f"{API_BASE_URL.rstrip('/')}/"
        f"{endpoint.lstrip('/')}"
    )


# ======================================================
# Base64 Conversion
# ======================================================

def image_to_base64(image_path: str | Path) -> str:
    """Convert an image file into a Base64 string."""

    image_file = Path(image_path)

    with image_file.open("rb") as image:
        return base64.b64encode(
            image.read()
        ).decode("utf-8")


def bytes_to_base64(image_bytes: bytes) -> str:
    """Convert bytes into a Base64 string."""

    return base64.b64encode(
        image_bytes
    ).decode("utf-8")


# ======================================================
# Date and Time
# ======================================================

def get_current_date() -> str:
    """Return the current date."""

    return datetime.now().strftime("%d-%m-%Y")


def get_current_time() -> str:
    """Return the current time."""

    return datetime.now().strftime("%H:%M:%S")


def get_timestamp() -> str:
    """Return the current date and time."""

    return datetime.now().strftime(
        "%d-%m-%Y %H:%M:%S"
    )


# ======================================================
# Notifications
# ======================================================

def notify(
    message: str,
    level: str = "info",
) -> None:
    """
    Display a Streamlit notification.

    Supported levels:
        success, error, warning, info
    """

    normalized_level = level.lower().strip()

    supported_levels = {
        "success",
        "error",
        "warning",
        "info",
    }

    if normalized_level not in supported_levels:
        raise ValueError(
            f"Invalid notification level '{level}'. "
            f"Choose from: "
            f"{', '.join(sorted(supported_levels))}."
        )

    getattr(
        st,
        normalized_level,
    )(str(message))


# ======================================================
# HTML Rendering
# ======================================================

def render_html(html: str) -> None:
    """
    Render trusted HTML without Markdown indentation issues.

    Use this only with application-controlled HTML. Escape
    untrusted user values before inserting them.
    """

    normalized_html = " ".join(
        line.strip()
        for line in str(html).splitlines()
    )

    st.markdown(
        normalized_html,
        unsafe_allow_html=True,
    )


# ======================================================
# JSON Parser
# ======================================================

def parse_json(response) -> dict:
    """Parse a response body as JSON."""

    try:
        data = response.json()
    except (ValueError, AttributeError):
        return {}

    return data if isinstance(data, dict) else {}


# ======================================================
# Path Helpers
# ======================================================

def file_exists(path: str | Path) -> bool:
    """Return whether a file exists."""

    return Path(path).is_file()


def folder_exists(path: str | Path) -> bool:
    """Return whether a folder exists."""

    return Path(path).is_dir()


# ======================================================
# Streamlit UI Helpers
# ======================================================

def refresh_page() -> None:
    """Rerun the current Streamlit page."""

    st.rerun()


def empty():
    """Create and return an empty placeholder."""

    return st.empty()


def divider() -> None:
    """Display a horizontal divider."""

    st.divider()


def space(lines: int = 1) -> None:
    """Add vertical spacing."""

    for _ in range(max(0, lines)):
        st.write("")


# ======================================================
# Downloads
# ======================================================

def download_json(
    data: Any,
    filename: str = "result.json",
) -> None:
    """Display a button for downloading JSON data."""

    st.download_button(
        label="⬇ Download",
        data=json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
            default=str,
        ),
        file_name=filename,
        mime="application/json",
    )


def download_text(
    text: str,
    filename: str = "report.txt",
) -> None:
    """Display a button for downloading text data."""

    st.download_button(
        label="⬇ Download",
        data=str(text),
        file_name=filename,
        mime="text/plain",
    )


# ======================================================
# Typography Helpers
# ======================================================

def center_heading(text: str) -> None:
    """Display a centered level-two heading."""

    safe_text = escape(str(text))

    render_html(
        f"<h2 style='text-align:center;'>"
        f"{safe_text}"
        f"</h2>"
    )


def card_title(text: str) -> None:
    """Display a card title."""

    st.markdown(f"### {text}")


def section_title(text: str) -> None:
    """Display a section title."""

    st.markdown(f"## {text}")