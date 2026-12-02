from langdetect import detect


def detect_language(text: str) -> str:
    """
    Detect the language of the input text.

    Returns:
        en, hi, bn, ta, te, mr, gu, pa, etc.
    """

    try:
        return detect(text)

    except Exception:
        return "en"