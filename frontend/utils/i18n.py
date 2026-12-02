"""
=========================================================
Aloo Sahayak 2.0
Internationalization (i18n) Utility
=========================================================

Central multilingual translation engine for the complete
Streamlit application.

Locale files are loaded from frontend/locales/<locale>.json.

Provides:
- Global language state management
- Locale JSON loading with Streamlit caching
- Nested and flat translation keys
- English fallback and safe missing-key handling
- Translation formatting
- Compatibility helpers for existing frontend pages
=========================================================
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

from utils.constants import DEFAULT_LANGUAGE, LANGUAGES, SESSION_KEYS


# =========================================================
# PROJECT PATHS AND DEFAULTS
# =========================================================

UTILS_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = UTILS_DIR.parent
LOCALES_DIR = FRONTEND_DIR / "locales"
DEFAULT_LOCALE_CODE = "en"

FALLBACK_LANGUAGE_NAMES = {
    "en": "English",
    "hi": "हिन्दी",
    "bn": "বাংলা",
    "mr": "मराठी",
    "gu": "ગુજરાતી",
    "ta": "தமிழ்",
    "te": "తెలుగు",
    "kn": "ಕನ್ನಡ",
    "ml": "മലയാളം",
    "pa": "ਪੰਜਾਬੀ",
    "ur": "اردو",
}

LANGUAGE_ALIASES = {
    "english": "en",
    "hindi": "hi", "हिंदी": "hi", "हिन्दी": "hi",
    "bengali": "bn", "bangla": "bn", "বাংলা": "bn",
    "marathi": "mr", "मराठी": "mr",
    "gujarati": "gu", "ગુજરાતી": "gu",
    "tamil": "ta", "தமிழ்": "ta",
    "telugu": "te", "తెలుగు": "te",
    "kannada": "kn", "ಕನ್ನಡ": "kn",
    "malayalam": "ml", "മലയാളം": "ml",
    "punjabi": "pa", "punjabi (gurmukhi)": "pa", "ਪੰਜਾਬੀ": "pa",
    "urdu": "ur", "اردو": "ur",
}

SUPPORTED_LOCALE_CODES = set(FALLBACK_LANGUAGE_NAMES)


# =========================================================
# LANGUAGE NORMALIZATION
# =========================================================

def _language_to_locale(language: Optional[str]) -> str:
    """
    Convert a locale code, configured display name, or common alias
    into a supported locale code. Unknown values fall back to English.

    LANGUAGES is normally {display_name: locale_code}; the reverse
    mapping is also accepted for backward compatibility.
    """
    raw = str(language or DEFAULT_LANGUAGE).strip()
    if not raw:
        raw = str(DEFAULT_LANGUAGE)

    normalized = raw.replace("_", "-").casefold()
    base_code = normalized.split("-", 1)[0]

    if base_code in SUPPORTED_LOCALE_CODES:
        return base_code

    if normalized in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[normalized]

    if isinstance(LANGUAGES, dict):
        for key, value in LANGUAGES.items():
            if str(key).strip().casefold() == normalized:
                if isinstance(value, str):
                    candidate = value.strip().lower()
                    if candidate in SUPPORTED_LOCALE_CODES:
                        return candidate

        for key, value in LANGUAGES.items():
            if str(value).strip().casefold() == normalized:
                candidate = str(key).strip().lower()
                if candidate in SUPPORTED_LOCALE_CODES:
                    return candidate

    # Compare native display names even if constants use English names.
    for code, display_name in FALLBACK_LANGUAGE_NAMES.items():
        if raw.casefold() == display_name.casefold():
            return code

    return DEFAULT_LOCALE_CODE


def get_language_display_name(language: str) -> str:
    """Return the configured display name for a language or locale."""
    locale = _language_to_locale(language)

    if isinstance(LANGUAGES, dict):
        # Standard project format: {display_name: locale_code}.
        for display_name, code in LANGUAGES.items():
            if isinstance(code, str) and code.strip().lower() == locale:
                return str(display_name)

        # Also support reverse format: {locale_code: display_name}.
        if locale in LANGUAGES:
            return str(LANGUAGES[locale])

    return FALLBACK_LANGUAGE_NAMES.get(locale, "English")


def get_available_languages() -> Dict[str, str]:
    """
    Return {display_name: locale_code} for locale files that exist.

    English is always included as a safe fallback, even if its locale
    file has not yet been created.
    """
    available: Dict[str, str] = {}

    configured: Dict[str, str] = {}
    if isinstance(LANGUAGES, dict):
        for key, value in LANGUAGES.items():
            # Standard format: display name -> locale code.
            if isinstance(value, str) and value.strip().lower() in SUPPORTED_LOCALE_CODES:
                configured[str(key)] = value.strip().lower()
            # Reverse format: locale code -> display name.
            elif str(key).strip().lower() in SUPPORTED_LOCALE_CODES:
                configured[str(value)] = str(key).strip().lower()

    # Add standard native names for locales missing from constants.
    for code, native_name in FALLBACK_LANGUAGE_NAMES.items():
        configured.setdefault(native_name, code)

    for display_name, locale_code in configured.items():
        locale_path = LOCALES_DIR / f"{locale_code}.json"
        if locale_path.is_file():
            available[display_name] = locale_code

    available.setdefault("English", DEFAULT_LOCALE_CODE)
    return available


# =========================================================
# SESSION LANGUAGE MANAGEMENT
# =========================================================

def _get_session_language_key() -> str:
    """Return the configured session-state key for app language."""
    if isinstance(SESSION_KEYS, dict):
        key = SESSION_KEYS.get("language")
        if key:
            return str(key)
    return "language"


def get_current_language() -> str:
    """
    Return the selected language in the existing display-name format.

    This deliberately preserves the session convention used by
    existing frontend modules and language selectors.
    """
    value = st.session_state.get(_get_session_language_key(), DEFAULT_LANGUAGE)
    return str(value or DEFAULT_LANGUAGE)


def get_current_locale() -> str:
    """Return the selected language as a normalized locale code."""
    return _language_to_locale(get_current_language())


def get_current_language_code() -> str:
    """Compatibility alias returning the normalized locale code."""
    return get_current_locale()


def set_current_language(language: str) -> None:
    """
    Set the app language while preserving the display-name convention.

    Accepts display names, locale codes, and common language aliases.
    Legacy form-language state is kept in sync. Answer-language
    preference is intentionally not overwritten.
    """
    if language is None or not str(language).strip():
        language = DEFAULT_LANGUAGE

    locale_code = _language_to_locale(str(language))
    display_name = get_language_display_name(locale_code)

    # Prefer the configured display name if constants provide one.
    for configured_name, configured_code in get_available_languages().items():
        if configured_code == locale_code:
            display_name = configured_name
            break

    session_key = _get_session_language_key()
    st.session_state[session_key] = display_name

    # Existing diagnosis forms read these legacy values.
    st.session_state["form_language"] = display_name
    st.session_state["diagnosis_form_language"] = display_name


# =========================================================
# LOCALE FILE LOADING
# =========================================================

@st.cache_data(show_spinner=False)
def _load_locale_file(locale_code: str) -> Dict[str, Any]:
    """Load and cache one locale JSON dictionary."""
    safe_code = _language_to_locale(locale_code)
    locale_path = LOCALES_DIR / f"{safe_code}.json"

    if not locale_path.is_file():
        return {}

    try:
        with locale_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as error:
        # Avoid crashing the UI because a locale file is malformed.
        print(f"[i18n] Could not load {locale_path.name}: {error}")
        return {}


def reload_translations() -> None:
    """Clear cached locale JSON; useful after editing locale files."""
    try:
        _load_locale_file.clear()
    except Exception:
        pass


# =========================================================
# NESTED / FLAT TRANSLATION LOOKUP
# =========================================================

def _get_nested_value(data: Dict[str, Any], key: str) -> Optional[Any]:
    """
    Resolve either a flat dotted key or a nested dotted path.

    Examples:
        {"chat.title": "Chat"}
        {"chat": {"title": "Chat"}}
    """
    if not isinstance(data, dict) or not isinstance(key, str):
        return None

    if key in data:
        return data[key]

    value: Any = data
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]

    return value


def t(
    key: str,
    default: Optional[str] = None,
    **kwargs: Any,
) -> str:
    """
    Translate a fixed UI key.

    Lookup order:
      1. Selected locale
      2. English locale
      3. Caller-provided default
      4. Key itself

    Arbitrary workbook question strings are not translated by this
    function unless they have corresponding locale JSON keys.
    """
    if not key:
        return ""

    current_locale = get_current_locale()
    value = _get_nested_value(_load_locale_file(current_locale), key)

    if value is None and current_locale != DEFAULT_LOCALE_CODE:
        value = _get_nested_value(
            _load_locale_file(DEFAULT_LOCALE_CODE),
            key,
        )

    if value is None:
        value = default if default is not None else key

    if not isinstance(value, str):
        value = str(value)

    if kwargs:
        try:
            value = value.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            # A missing interpolation value must not break the UI.
            pass

    return value


# =========================================================
# COMPATIBILITY ALIASES
# =========================================================

def translate(
    key: str,
    default: Optional[str] = None,
    **kwargs: Any,
) -> str:
    """Compatibility alias for t()."""
    return t(key, default, **kwargs)


def get_text(
    key: str,
    default: Optional[str] = None,
    **kwargs: Any,
) -> str:
    """Compatibility alias for t()."""
    return t(key, default, **kwargs)


def get_translation(
    key: str,
    default: Optional[str] = None,
    **kwargs: Any,
) -> str:
    """Compatibility alias for t()."""
    return t(key, default, **kwargs)


# =========================================================
# LOCALE DATA / TRANSLATION CHECKS
# =========================================================

def get_locale_data(locale: Optional[str] = None) -> Dict[str, Any]:
    """Return the loaded translation dictionary for a locale."""
    locale_code = _language_to_locale(locale or get_current_locale())
    return _load_locale_file(locale_code)


def translation_exists(
    key: str,
    locale: Optional[str] = None,
) -> bool:
    """Return True only when the key exists in the requested locale."""
    locale_code = _language_to_locale(locale or get_current_locale())
    return (
        _get_nested_value(_load_locale_file(locale_code), key)
        is not None
    )


# =========================================================
# INITIALIZATION / TEXT DIRECTION
# =========================================================

def initialize_i18n() -> None:
    """Initialize the language session key without overwriting a choice."""
    session_key = _get_session_language_key()
    st.session_state.setdefault(session_key, DEFAULT_LANGUAGE)


def get_text_direction() -> str:
    """Return RTL for Urdu and LTR for the other supported locales."""
    return "rtl" if get_current_locale() == "ur" else "ltr"


# =========================================================
# PUBLIC API
# =========================================================

__all__ = [
    "t",
    "translate",
    "get_text",
    "get_translation",
    "get_current_language",
    "get_current_locale",
    "get_current_language_code",
    "set_current_language",
    "get_available_languages",
    "get_language_display_name",
    "get_locale_data",
    "translation_exists",
    "initialize_i18n",
    "reload_translations",
    "get_text_direction",
]
