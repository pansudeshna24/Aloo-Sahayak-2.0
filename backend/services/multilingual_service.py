"""
Aloo Sahayak 2.0 - Multilingual retrieval service.

Responsibilities:
    1. Detect the language of the farmer's query.
    2. Translate non-English queries into English.
    3. Run the existing English-optimized hybrid retrieval.
    4. Return the original query, translated query, detected language,
       and retrieved chunks to the RAG service.

The target answer language is intentionally resolved in rag_service.py.
This module only prepares the query for retrieval; it does not decide
the language in which the final answer must be generated.
"""

from typing import Any, Dict

from backend.ai.multilingual.multilingual_retrieval import retrieve
from backend.ai.translation.language_detector import detect_language
from backend.ai.translation.gemini_translator import translate_to_english


def _normalize_detected_language(language: Any) -> str:
    """Return a normalized ISO language code, defaulting safely to English."""
    if not isinstance(language, str) or not language.strip():
        return "en"

    normalized = language.strip().casefold().replace("_", "-")
    return normalized.split("-", 1)[0]


def multilingual_search(query: str) -> Dict[str, Any]:
    """
    Detect and translate a query before running hybrid retrieval.

    Args:
        query: Non-empty farmer question in a supported language.

    Returns:
        {
            "original_query": str,
            "translated_query": str,
            "language": str,
            "chunks": list
        }
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")

    original_query = query.strip()

    # 1. Detect the user's input language.
    detected = detect_language(original_query)
    language = _normalize_detected_language(detected)

    print(f"\nDetected Language: {language}")

    # 2. Translate the query to English only when needed.
    if language != "en":
        english_query = translate_to_english(original_query)

        if not isinstance(english_query, str) or not english_query.strip():
            raise RuntimeError(
                "The query translation service returned an empty or invalid result."
            )

        english_query = english_query.strip()

        print("\nTranslated Query:")
        print(english_query)
    else:
        english_query = original_query

    # 3. Existing hybrid retrieval remains English-optimized.
    chunks = retrieve(
        query=english_query,
        language="en",
        final_k=5,
    )

    if chunks is None:
        chunks = []

    if not isinstance(chunks, list):
        raise TypeError("The hybrid retrieval service must return a list of chunks.")

    # 4. Return retrieval data. Final response language is selected later
    #    by rag_service.rag_chat(target_language=...).
    return {
        "original_query": original_query,
        "translated_query": english_query,
        "language": language,
        "chunks": chunks,
    }
