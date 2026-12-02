from langdetect import detect


def detect_language(text):

    try:

        language = detect(text)

        supported_languages = [
            "en",
            "hi",
            "bn",
            "ta",
            "te",
            "mr"
        ]

        if language in supported_languages:
            return language

        return "en"

    except Exception:
        return "en"