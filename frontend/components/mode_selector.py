"""
=========================================================
Aloo Sahayak 2.0
Mode Selector Component
=========================================================

Reusable Search Mode / Disease Diagnosis selector.
=========================================================
"""

import streamlit as st

from utils.constants import MODES, PAGES
from utils.session import get_mode, navigate, set_mode


MODE_DETAILS = {
    "Search Mode": {
        "icon": "🔍",
        "description": (
            "Ask agricultural questions, upload an optional image, "
            "and continue with follow-up questions."
        ),
        "page": PAGES["search"],
    },
    "Disease Diagnosis": {
        "icon": "🩺",
        "description": (
            "Follow a step-by-step workflow, answer all 8 symptom "
            "questions on one page, and receive disease and treatment information."
        ),
        "page": PAGES["diagnostic"],
        "legacy_mode": "Diagnostic Mode",
    },
}


def _canonical_mode(mode: str) -> str:
    """Accept the old persisted mode name while displaying the new name."""
    if mode == "Diagnostic Mode":
        return "Disease Diagnosis"
    return mode


def _get_mode_index(mode: str) -> int:
    options = list(MODE_DETAILS.keys())
    mode = _canonical_mode(mode)
    try:
        return options.index(mode)
    except ValueError:
        return 0


def _select_mode(mode: str) -> None:
    if mode not in MODE_DETAILS:
        raise ValueError(f"Unsupported application mode: {mode}")

    # Keep compatibility with the existing MODES dictionary/session code.
    # The UI name is now Disease Diagnosis, while older sessions may still
    # store Diagnostic Mode.
    storage_mode = mode
    if mode == "Disease Diagnosis" and "Disease Diagnosis" not in MODES:
        storage_mode = "Diagnostic Mode"

    set_mode(storage_mode)


def _open_mode(mode: str) -> None:
    details = MODE_DETAILS.get(mode)
    if not details:
        raise ValueError(f"Unsupported application mode: {mode}")
    _select_mode(mode)
    navigate(details["page"])
    st.rerun()


def _render_mode_cards(selected_mode: str, *, key: str) -> str | None:
    columns = st.columns(len(MODE_DETAILS), gap="large")
    clicked_mode = None
    selected_mode = _canonical_mode(selected_mode)

    for column, (mode, details) in zip(columns, MODE_DETAILS.items()):
        with column:
            with st.container(border=True):
                st.markdown(f"### {details['icon']} {mode}")
                st.write(details["description"])
                is_selected = selected_mode == mode
                if is_selected:
                    st.success("Selected")
                if st.button(
                    "Selected" if is_selected else f"Select {mode}",
                    key=f"{key}_{mode.lower().replace(' ', '_')}",
                    type="primary" if is_selected else "secondary",
                    use_container_width=True,
                    disabled=is_selected,
                ):
                    clicked_mode = mode
    return clicked_mode


def render_mode_selector(
    *,
    key: str = "mode_selector",
    card_layout: bool = True,
    show_open_button: bool = True,
    navigate_on_selection: bool = False,
) -> str:
    current_mode = _canonical_mode(get_mode())
    options = list(MODE_DETAILS.keys())

    st.markdown("### Choose Application Mode")

    if card_layout:
        clicked_mode = _render_mode_cards(current_mode, key=key)
        selected_mode = current_mode
        if clicked_mode:
            _select_mode(clicked_mode)
            selected_mode = clicked_mode
            if navigate_on_selection:
                _open_mode(selected_mode)
            st.rerun()
    else:
        selected_mode = st.radio(
            "Application Mode",
            options=options,
            index=_get_mode_index(current_mode),
            horizontal=True,
            key=f"{key}_radio",
        )
        if selected_mode != current_mode:
            _select_mode(selected_mode)
            if navigate_on_selection:
                _open_mode(selected_mode)

    details = MODE_DETAILS[selected_mode]
    st.caption(details["description"])

    if show_open_button and st.button(
        f"{details['icon']} Open {selected_mode}",
        type="primary",
        use_container_width=True,
        key=f"{key}_open",
    ):
        _open_mode(selected_mode)

    return selected_mode