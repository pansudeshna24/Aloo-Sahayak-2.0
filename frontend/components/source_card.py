"""
=========================================================
Aloo Sahayak 2.0
Source Card Component
=========================================================

Displays references and evidence returned by Search or
Diagnostic services.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from typing import Any
from urllib.parse import urlparse

import streamlit as st


# ==========================================================
# Source Helpers
# ==========================================================

def _is_safe_url(url: str) -> bool:
    """Return whether a URL uses an allowed web protocol."""

    try:
        parsed_url = urlparse(url)
    except (TypeError, ValueError):
        return False

    return (
        parsed_url.scheme in {"http", "https"}
        and bool(parsed_url.netloc)
    )


def _get_source_value(
    source: dict[str, Any],
    *keys: str,
):
    """Return the first populated source value."""

    for key in keys:
        value = source.get(key)

        if value not in (None, "", [], {}):
            return value

    return None


def _normalize_relevance(value) -> float | None:
    """Convert a relevance score into a percentage."""

    if value is None:
        return None

    try:
        relevance = float(value)
    except (TypeError, ValueError):
        return None

    if relevance <= 1:
        relevance *= 100

    return max(0.0, min(relevance, 100.0))


# ==========================================================
# Source Metadata
# ==========================================================

def _render_source_metadata(source: dict[str, Any]) -> None:
    """Render source author, publisher, and publication date."""

    author = _get_source_value(
        source,
        "author",
        "authors",
    )

    publisher = _get_source_value(
        source,
        "publisher",
        "organization",
        "domain",
    )

    published_date = _get_source_value(
        source,
        "published_date",
        "publication_date",
        "date",
        "year",
    )

    metadata = []

    if author:
        if isinstance(author, list):
            author = ", ".join(str(item) for item in author)

        metadata.append(f"Author: {author}")

    if publisher:
        metadata.append(f"Publisher: {publisher}")

    if published_date:
        metadata.append(f"Published: {published_date}")

    if metadata:
        st.caption(" • ".join(metadata))


# ==========================================================
# Source Card
# ==========================================================

def render_source_card(
    source: dict[str, Any] | str,
    *,
    index: int | None = None,
) -> None:
    """Render one reference source."""

    if isinstance(source, str):
        source = {
            "title": source,
        }

    if not isinstance(source, dict):
        return

    title = _get_source_value(
        source,
        "title",
        "name",
        "document",
    ) or "Reference Source"

    description = _get_source_value(
        source,
        "snippet",
        "description",
        "summary",
        "content",
    )

    url = _get_source_value(
        source,
        "url",
        "link",
        "source_url",
    )

    relevance = _normalize_relevance(
        _get_source_value(
            source,
            "relevance",
            "relevance_score",
            "score",
        )
    )

    heading = (
        f"{index}. {title}"
        if index is not None
        else str(title)
    )

    with st.container(border=True):
        st.markdown(f"#### 📄 {heading}")

        _render_source_metadata(source)

        if description:
            st.write(str(description))

        if relevance is not None:
            st.caption(f"Relevance: {relevance:.1f}%")
            st.progress(relevance / 100)

        if url and _is_safe_url(str(url)):
            st.link_button(
                "Open Source ↗",
                str(url),
                use_container_width=True,
            )


# ==========================================================
# Sources List
# ==========================================================

def render_sources(
    sources: list | None,
    *,
    title: str = "Sources and References",
    expanded: bool = False,
) -> None:
    """Render a collection of reference sources."""

    if not sources:
        return

    if not isinstance(sources, list):
        st.warning("Sources were returned in an unsupported format.")
        return

    with st.expander(
        f"📚 {title} ({len(sources)})",
        expanded=expanded,
    ):
        for index, source in enumerate(sources, start=1):
            render_source_card(
                source,
                index=index,
            )