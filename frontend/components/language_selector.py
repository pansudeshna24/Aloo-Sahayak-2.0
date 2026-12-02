
"""
=========================================================
Aloo Sahayak 2.0
Global Language Selector Component
=========================================================

Reusable application-wide language selector.

Features:
- Supports all languages with available locale JSON files.
- Displays native language names and icons.
- Stores the selected locale through the central i18n utility.
- Synchronizes multiple selector instances.
- Supports navbar, sidebar and settings placements.
- Preserves compatibility with existing application imports.

Locale files:
    frontend/locales/en.json
    frontend/locales/hi.json
    frontend/locales/bn.json
    ...

Author: Sudeshna Pan
=========================================================
"""

from __future__ import annotations

from typing import Dict

import streamlit as st

from utils.i18n import (
    get_available_languages,
    get_current_language,
    get_current_locale,
    set_current_language,
    t,
)


# =====================================================
# LANGUAGE ICONS
# =====================================================

LANGUAGE_ICONS: Dict[str, str] = {
    "en": "🇬🇧",
    "hi": "🇮🇳",
    "bn": "🇮🇳",
    "mr": "🇮🇳",
    "gu": "🇮🇳",
    "ta": "🇮🇳",
    "te": "🇮🇳",
    "kn": "🇮🇳",
    "ml": "🇮🇳",
    "pa": "🇮🇳",
    "ur": "🇵🇰",
}


# =====================================================
# GET CURRENT LANGUAGE
# =====================================================

def get_selected_language() -> str:
    """
    Return the currently selected application language.

    The central i18n utility stores the normalized locale code,
    for example:
        en
        hi
        bn
    """
    return get_current_language()


# =====================================================
# SET LANGUAGE
# =====================================================

def set_language(language: str) -> None:
    """
    Update the selected application language globally.

    Accepts:
        English
        Hindi
        Bengali
        en
        hi
        bn

    The central i18n utility normalizes the value.
    """
    set_current_language(language)

    # Keep older diagnostic forms compatible with the global UI language.
    # The AI answer language is intentionally not changed here.
    try:
        selected_locale = get_current_locale()
        st.session_state["form_language"] = selected_locale
        st.session_state["diagnosis_form_language"] = selected_locale
    except Exception:
        # The central i18n state remains authoritative.
        pass


# =====================================================
# GET LANGUAGE OPTIONS
# =====================================================

def _get_language_options() -> Dict[str, str]:
    """
    Get all languages whose locale JSON files exist.

    Returns:
        {
            "English": "en",
            "हिन्दी": "hi",
            "বাংলা": "bn"
        }

    The display name is the dictionary key.
    The locale code is the dictionary value.
    """

    languages = get_available_languages()

    if not isinstance(languages, dict) or not languages:
        return {"English": "en"}

    valid_languages: Dict[str, str] = {}

    for display_name, locale_code in languages.items():

        if not display_name or not locale_code:
            continue

        valid_languages[str(display_name)] = str(
            locale_code
        ).lower()

    return valid_languages or {"English": "en"}


# =====================================================
# FIND CURRENT DISPLAY LANGUAGE
# =====================================================

def _resolve_current_display_language(
    languages: Dict[str, str],
    current_language: str,
) -> str:
    """
    Resolve the current session language to a display name.

    Supports:
        English -> English
        en      -> English
        hi      -> हिन्दी
        Hindi   -> हिन्दी
    """

    if not languages:
        return "English"

    current_value = str(
        current_language or ""
    ).strip()

    current_lower = current_value.casefold()

    # -------------------------------------------------
    # Exact display-name match
    # -------------------------------------------------

    if current_value in languages:
        return current_value

    # -------------------------------------------------
    # Locale-code match
    # -------------------------------------------------

    for display_name, locale_code in languages.items():

        if str(locale_code).casefold() == current_lower:
            return display_name

    # -------------------------------------------------
    # Case-insensitive display-name match
    # -------------------------------------------------

    for display_name in languages:

        if str(display_name).casefold() == current_lower:
            return display_name

    # -------------------------------------------------
    # Safe fallback to English
    # -------------------------------------------------

    for display_name, locale_code in languages.items():

        if str(locale_code).lower() == "en":
            return display_name

    # -------------------------------------------------
    # Final fallback
    # -------------------------------------------------

    return next(iter(languages))


# =====================================================
# FORMAT LANGUAGE OPTION
# =====================================================

def _format_language_option(
    display_name: str,
    languages: Dict[str, str],
) -> str:
    """
    Format each language option with its corresponding icon.

    Example:
        🇬🇧 English
        🇮🇳 हिन्दी
        🇮🇳 বাংলা
    """

    locale_code = languages.get(
        display_name,
        "en",
    )

    icon = LANGUAGE_ICONS.get(
        str(locale_code).lower(),
        "🌐",
    )

    return f"{icon} {display_name}"


# =====================================================
# LANGUAGE CHANGE CALLBACK
# =====================================================

def _handle_language_change(
    widget_key: str,
    languages: Dict[str, str],
) -> None:
    """
    Handle a language change from any selector instance.

    Streamlit invokes this callback before rerunning the page.

    Updating the central i18n language here allows the other
    selector instances to synchronize on the next render.
    """

    selected_display = st.session_state.get(
        widget_key
    )

    if not selected_display:
        return

    selected_locale = languages.get(
        selected_display
    )

    if not selected_locale:
        return

    current_locale = get_current_locale()

    if selected_locale != current_locale:
        set_language(selected_locale)


# =====================================================
# RENDER LANGUAGE SELECTOR
# =====================================================

def render_language_selector(
    location: str = "default",
) -> str:
    """
    Render the global application language selector.

    Parameters
    ----------
    location:
        Unique identifier for each selector instance.

        Examples:
            navbar
            sidebar
            settings

    Returns
    -------
    str
        Selected display language.

    Notes
    -----
    Different locations must use different widget keys.
    All instances share the same application language.
    """

    languages = _get_language_options()

    language_list = list(languages.keys())

    if not language_list:
        language_list = ["English"]
        languages = {"English": "en"}

    # -------------------------------------------------
    # Resolve current global language
    # -------------------------------------------------

    current_language = get_selected_language()

    current_display = _resolve_current_display_language(
        languages,
        current_language,
    )

    current_index = language_list.index(
        current_display
    )

    # -------------------------------------------------
    # Create a unique key for this selector
    # -------------------------------------------------

    safe_location = str(
        location or "default"
    ).strip()

    widget_key = (
        f"language_selector_{safe_location}"
    )

    # -------------------------------------------------
    # Synchronize this widget with global language.
    #
    # This is performed before creating the widget.
    # It allows navbar/sidebar/settings selectors to
    # display the same selected language.
    # -------------------------------------------------

    if (
        widget_key not in st.session_state
        or st.session_state.get(widget_key) != current_display
    ):
        st.session_state[widget_key] = current_display

    # -------------------------------------------------
    # Render selector
    # -------------------------------------------------

    selected_display = st.selectbox(

        label=t(
            "language.selector_label",
            default="Application Language",
        ),

        options=language_list,

        index=current_index,

        key=widget_key,

        format_func=lambda option: (
            _format_language_option(
                option,
                languages,
            )
        ),

        label_visibility="collapsed",

        help=t(
            "language.selector_help",
            default="Choose your application language.",
        ),

        on_change=_handle_language_change,

        args=(
            widget_key,
            languages,
        ),
    )

    return selected_display


# =====================================================
# COMPACT LANGUAGE SELECTOR
# =====================================================

def render_compact_language_selector(
    location: str = "compact",
) -> str:
    """
    Render a compact selector.

    This wrapper is retained for compatibility with
    existing sidebar and settings components.
    """

    return render_language_selector(
        location=location
    )


# =====================================================
# EXPORTS
# =====================================================

__all__ = [
    "render_language_selector",
    "render_compact_language_selector",
    "get_selected_language",
    "set_language",
]
