SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "or": "Odia",
    "as": "Assamese"
}


def is_supported(language: str) -> bool:
    """
    Check whether a language is supported.
    """

    return language in SUPPORTED_LANGUAGES


def get_language_name(language: str) -> str:
    """
    Convert language code into readable language name.
    """

    return SUPPORTED_LANGUAGES.get(language, "English")


def normalize_language(language: str) -> str:
    """
    Normalize unsupported languages to English.
    """

    if language not in SUPPORTED_LANGUAGES:
        return "en"

    return language