"""
=========================================================
Aloo Sahayak 2.0
Accordion Component
=========================================================

Provides reusable expandable sections for treatments,
results, FAQs, and additional information.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import streamlit as st


# ==========================================================
# Content Rendering
# ==========================================================

def _render_content(content: Any) -> None:
    """Render supported accordion content."""

    if content is None:
        return

    if callable(content):
        content()
        return

    if isinstance(content, str):
        st.markdown(content)
        return

    if isinstance(content, dict):
        for key, value in content.items():
            label = str(key).replace("_", " ").title()

            if isinstance(value, (list, dict)):
                st.markdown(f"**{label}**")
                _render_content(value)
            else:
                st.write(f"**{label}:** {value}")

        return

    if isinstance(content, (list, tuple, set)):
        for item in content:
            if isinstance(item, dict):
                _render_content(item)
            else:
                st.markdown(f"- {item}")

        return

    st.write(content)


# ==========================================================
# Accordion Section
# ==========================================================

def render_accordion_section(
    title: str,
    content: Any,
    *,
    icon: str | None = None,
    expanded: bool = False,
) -> None:
    """Render one expandable accordion section."""

    heading = f"{icon} {title}" if icon else title

    with st.expander(
        heading,
        expanded=expanded,
    ):
        _render_content(content)


# ==========================================================
# Accordion Collection
# ==========================================================

def render_accordion(
    items: list[dict[str, Any]],
    *,
    first_expanded: bool = False,
) -> None:
    """
    Render a collection of accordion sections.

    Each item may contain:
        title: Required section title.
        content: Text, list, dictionary, or callable.
        icon: Optional heading icon.
        expanded: Optional explicit initial state.
    """

    if not items:
        return

    for index, item in enumerate(items):
        if not isinstance(item, dict):
            continue

        title = item.get("title")

        if not title:
            continue

        expanded = item.get(
            "expanded",
            first_expanded and index == 0,
        )

        render_accordion_section(
            title=str(title),
            content=item.get("content"),
            icon=item.get("icon"),
            expanded=bool(expanded),
        )


# ==========================================================
# Custom Accordion Context
# ==========================================================

@contextmanager
def accordion_section(
    title: str,
    *,
    icon: str | None = None,
    expanded: bool = False,
) -> Iterator[None]:
    """
    Create an expandable section for custom Streamlit UI.

    Example:
        with accordion_section("Treatment", icon="💊"):
            st.write("Treatment information")
    """

    heading = f"{icon} {title}" if icon else title

    with st.expander(
        heading,
        expanded=expanded,
    ):
        yield