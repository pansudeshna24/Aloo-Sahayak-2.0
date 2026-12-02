
"""
Presentation-only translation helpers for the workbook-driven Dynamic CoT engine.

The Excel workbook remains the canonical source of diagnostic content.
Only farmer-facing display strings are translated. IDs, route identifiers,
stored answer values, workbook records and diagnostic logic remain unchanged.

The Gemini translator is imported lazily, so importing this module does not
require the Gemini SDK until a non-English translation is requested.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable, List, Optional


# Supported language names, native names and language codes.
_LANGUAGE_ALIASES = {
    "english": "en",
    "en": "en",
    "hindi": "hi",
    "हिंदी": "hi",
    "hi": "hi",
    "bengali": "bn",
    "বাংলা": "bn",
    "bangla": "bn",
    "bn": "bn",
    "gujarati": "gu",
    "ગુજરાતી": "gu",
    "gu": "gu",
    "marathi": "mr",
    "मराठी": "mr",
    "mr": "mr",
    "punjabi": "pa",
    "ਪੰਜਾਬੀ": "pa",
    "pa": "pa",
    "tamil": "ta",
    "தமிழ்": "ta",
    "ta": "ta",
    "telugu": "te",
    "తెలుగు": "te",
    "te": "te",
    "kannada": "kn",
    "ಕನ್ನಡ": "kn",
    "kn": "kn",
    "malayalam": "ml",
    "മലയാളം": "ml",
    "ml": "ml",
    "odia": "or",
    "oriya": "or",
    "ଓଡ଼ିଆ": "or",
    "or": "or",
    "urdu": "ur",
    "اردو": "ur",
    "ur": "ur",
    "assamese": "as",
    "অসমীয়া": "as",
    "as": "as",
    "nepali": "ne",
    "नेपाली": "ne",
    "ne": "ne",
}

# English display names for supported language codes.
_LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
    "gu": "Gujarati",
    "mr": "Marathi",
    "pa": "Punjabi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "or": "Odia",
    "ur": "Urdu",
    "as": "Assamese",
    "ne": "Nepali",
}


def normalize_language(language: Optional[str]) -> str:
    """
    Normalize a language name or code to a supported language code.

    Examples:
        Hindi       -> hi
        hi          -> hi
        hi-IN       -> hi
        Bengali     -> bn
        English     -> en
        None        -> en

    Unsupported languages default to English.
    """
    if language is None:
        return "en"

    raw = str(language).strip().casefold()

    if not raw:
        return "en"

    # Support locale formats such as hi_IN and hi-IN.
    normalized = raw.replace("_", "-")

    # First check the complete language name/code.
    if normalized in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[normalized]

    # Then check the base language code.
    base_language = normalized.split("-", 1)[0]

    return _LANGUAGE_ALIASES.get(base_language, "en")


@lru_cache(maxsize=8192)
def _translate_cached(text: str, language: str) -> str:
    """
    Translate one English display string.

    Results are cached to avoid repeated Gemini API calls.
    If translation fails, the original English text is returned.
    """
    if not text or language == "en":
        return text

    try:
        # Lazy import: Gemini is required only when translation is requested.
        from backend.ai.translation.gemini_translator import (
            translate_from_english,
        )

        translated = translate_from_english(text, language)

        # Support dictionary-based translator responses.
        if isinstance(translated, dict):
            translated = (
                translated.get("translated_text")
                or translated.get("translation")
                or translated.get("text")
            )

        translated = str(translated or "").strip()

        return translated if translated else text

    except Exception:
        # Translation failure must never interrupt diagnosis.
        return text


def translate_text(
    text: Any,
    language: Optional[str] = None,
) -> str:
    """
    Translate a single display string.

    None becomes an empty string. Other values are safely converted
    to strings before translation.
    """
    if text is None:
        return ""

    language_code = normalize_language(language)

    return _translate_cached(str(text), language_code)


def translate_many(
    values: Iterable[Any],
    language: Optional[str] = None,
) -> List[str]:
    """
    Translate an ordered collection of display strings.

    The original order and number of items are preserved.
    """
    return [
        translate_text(value, language)
        for value in values
    ]


def language_name(language: Optional[str]) -> str:
    """
    Return the English display name of a supported language.

    Examples:
        hi -> Hindi
        Hindi -> Hindi
        bn -> Bengali
        unknown -> English
    """
    language_code = normalize_language(language)

    return _LANGUAGE_NAMES.get(language_code, "English")


def clear_translation_cache() -> None:
    """
    Clear cached translations.

    Call this after changing the translation provider or its configuration.
    """
    _translate_cached.cache_clear()
