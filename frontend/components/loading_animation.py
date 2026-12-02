"""
=========================================================
Aloo Sahayak 2.0
Loading Animation Component
=========================================================

Displays reusable loading, success, and diagnosis
animations with a Streamlit fallback.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import json
from contextlib import contextmanager
from html import escape
from pathlib import Path
from typing import Iterator

import streamlit as st

from utils.helpers import render_html

try:
    from streamlit_lottie import st_lottie
except ImportError:
    st_lottie = None


# ==========================================================
# Asset Paths
# ==========================================================

FRONTEND_DIR = Path(__file__).resolve().parent.parent
LOTTIE_DIR = FRONTEND_DIR / "assets" / "lottie"


# ==========================================================
# Animation Loading
# ==========================================================

@st.cache_data(show_spinner=False)
def load_lottie_animation(
    filename: str,
) -> dict | None:
    """Load and validate a local Lottie JSON animation."""

    safe_filename = Path(filename).name
    animation_file = LOTTIE_DIR / safe_filename

    if not animation_file.is_file():
        return None

    try:
        with animation_file.open(
            "r",
            encoding="utf-8",
        ) as file:
            animation = json.load(file)
    except (OSError, json.JSONDecodeError):
        return None

    return animation if isinstance(animation, dict) else None


# ==========================================================
# Generic Animation
# ==========================================================

def render_loading_animation(
    *,
    message: str = "Loading...",
    filename: str = "loading.json",
    height: int = 180,
    key: str | None = None,
) -> None:
    """Render a Lottie animation or standard fallback."""

    animation = load_lottie_animation(filename)

    if animation is not None and st_lottie is not None:
        st_lottie(
            animation,
            height=height,
            key=key,
            loop=True,
            quality="high",
        )
    else:
        render_html(
            """
            <div
                style="
                    text-align:center;
                    font-size:2.25rem;
                    padding:0.75rem;
                "
            >
                ⏳
            </div>
            """
        )

    safe_message = escape(str(message))

    render_html(
        f"""
        <p style="text-align:center;">
            {safe_message}
        </p>
        """
    )


# ==========================================================
# Diagnosis Animation
# ==========================================================

def render_diagnosis_animation(
    message: str = "Analyzing crop information...",
) -> None:
    """Render the diagnostic analysis animation."""

    render_loading_animation(
        message=message,
        filename="diagnosis.json",
        height=200,
        key="diagnosis_loading_animation",
    )


# ==========================================================
# Success Animation
# ==========================================================

def render_success_animation(
    message: str = "Completed successfully.",
) -> None:
    """Render a non-looping success animation."""

    animation = load_lottie_animation("success.json")

    if animation is not None and st_lottie is not None:
        st_lottie(
            animation,
            height=170,
            key="success_animation",
            loop=False,
            quality="high",
        )
    else:
        render_html(
            """
            <div
                style="
                    text-align:center;
                    font-size:3rem;
                    padding:0.5rem;
                "
            >
                ✅
            </div>
            """
        )

    st.success(message)


# ==========================================================
# Loading Context
# ==========================================================

@contextmanager
def loading_state(
    message: str = "Please wait...",
) -> Iterator[None]:
    """Display a spinner while an operation executes."""

    with st.spinner(message):
        yield