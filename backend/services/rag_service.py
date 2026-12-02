
"""Multilingual hybrid RAG service.

Confidence represents retrieval quality, not disease probability or CNN
confidence. Generation and translation failures are handled separately.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from backend.services.multilingual_service import multilingual_search
from backend.services.prompt_builder import build_prompt
from backend.services.groq_service import generate_answer
from backend.services.confidence_service import calculate_confidence
from backend.ai.translation.gemini_translator import translate_from_english


_LANGUAGE_ALIASES = {
    "en": "en", "eng": "en", "english": "en",
    "hi": "hi", "hin": "hi", "hindi": "hi",
    "bn": "bn", "ben": "bn", "bengali": "bn", "bangla": "bn",
    "gu": "gu", "guj": "gu", "gujarati": "gu",
    "mr": "mr", "mar": "mr", "marathi": "mr",
    "pa": "pa", "pan": "pa", "punjabi": "pa",
    "ta": "ta", "tam": "ta", "tamil": "ta",
    "te": "te", "tel": "te", "telugu": "te",
    "kn": "kn", "kan": "kn", "kannada": "kn",
    "ml": "ml", "mal": "ml", "malayalam": "ml",
    "or": "or", "ori": "or", "odia": "or",
    "ur": "ur", "urd": "ur", "urdu": "ur",
    "as": "as", "asm": "as", "assamese": "as",
    "ne": "ne", "nep": "ne", "nepali": "ne",
}


def _normalize_language_code(
    language: Optional[str],
) -> Optional[str]:
    if language is None:
        return None

    if not isinstance(language, str):
        raise TypeError("target_language must be a string or None.")

    cleaned = language.strip().casefold()

    if not cleaned:
        return None

    base_code = cleaned.replace("_", "-").split("-", 1)[0]

    return (
        _LANGUAGE_ALIASES.get(cleaned)
        or _LANGUAGE_ALIASES.get(base_code)
    )


def _get_chunk_source(chunk: Dict[str, Any]) -> str:
    metadata = chunk.get("metadata")

    if not isinstance(metadata, dict):
        metadata = {}

    source = chunk.get("source") or metadata.get("source")

    return str(source) if source else "Unknown source"


def _collect_unique_sources(
    chunks: List[Dict[str, Any]],
) -> List[str]:
    sources = []
    seen = set()

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue

        source = _get_chunk_source(chunk)

        if source not in seen:
            seen.add(source)
            sources.append(source)

    return sources


def _resolve_output_language(
    target_language: Optional[str],
    detected_language: Optional[str],
) -> str:
    requested = _normalize_language_code(target_language)
    detected = _normalize_language_code(detected_language)

    if target_language and requested is None:
        raise ValueError(
            f"Unsupported target_language: {target_language!r}"
        )

    return requested or detected or "en"


def _translate_answer_if_required(
    answer: str,
    output_language: str,
) -> str:
    if output_language == "en":
        return answer

    translated = translate_from_english(
        answer,
        output_language,
    )

    if not isinstance(translated, str) or not translated.strip():
        raise RuntimeError(
            "The translation service returned an empty answer."
        )

    return translated.strip()


def _validate_history(
    conversation_history: Optional[List[Dict[str, str]]],
) -> None:
    if conversation_history is not None and not isinstance(
        conversation_history, list
    ):
        raise TypeError(
            "conversation_history must be a list or None."
        )

    for index, turn in enumerate(conversation_history or []):
        if not isinstance(turn, dict):
            raise TypeError(
                f"conversation_history[{index}] must be a dictionary."
            )

        if not isinstance(turn.get("content"), str):
            raise TypeError(
                f"conversation_history[{index}]['content'] must be a string."
            )


def _build_response_metadata(
    chunks: List[Dict[str, Any]],
    detected_language: str,
) -> Dict[str, Any]:
    return {
        "detected_language": (
            _normalize_language_code(detected_language) or "en"
        ),
        "sources": _collect_unique_sources(chunks),
        "confidence": calculate_confidence(chunks),
        "confidence_type": "retrieval_quality_heuristic",
        "retrieved_chunk_count": len(chunks),
    }


def rag_chat(
    query: str,
    target_language: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Execute multilingual hybrid RAG.

    Retrieval and input-validation errors raise normally.
    Generation failures and translation failures return separate statuses.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")

    _validate_history(conversation_history)

    # 1. Retrieve relevant document chunks.
    retrieval = multilingual_search(query.strip())

    if not isinstance(retrieval, dict):
        raise TypeError(
            "multilingual_search must return a dictionary."
        )

    detected_language = retrieval.get("language") or "en"

    translated_query = (
        retrieval.get("translated_query") or query.strip()
    )

    chunks = retrieval.get("chunks") or []

    if not isinstance(chunks, list):
        raise TypeError(
            "retrieval['chunks'] must be a list."
        )

    # 2. Resolve output language.
    output_language = _resolve_output_language(
        target_language,
        detected_language,
    )

    # 3. Collect source and confidence metadata.
    metadata = _build_response_metadata(
        chunks,
        detected_language,
    )

    # 4. Construct grounded prompt.
    prompt = build_prompt(
        translated_query,
        chunks,
        conversation_history=conversation_history,
    )

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(
            "build_prompt returned an empty or invalid prompt."
        )

    # 5. Generate answer.
    try:
        answer = generate_answer(prompt)

        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError(
                "The RAG language model returned an empty answer."
            )

        answer = answer.strip()

    except Exception as exc:
        return {
            "success": False,
            "rag_status": "unavailable",
            "answer": (
                "The RAG explanation is temporarily unavailable. "
                "Please try again later or consult the retrieved "
                "source documents."
            ),
            "language": "en",
            "requested_language": output_language,
            **metadata,
            "error_type": type(exc).__name__,
        }

    # 6. Translate generated answer separately.
    try:
        translated_answer = _translate_answer_if_required(
            answer,
            output_language,
        )

    except Exception as exc:
        # Preserve the valid English answer if translation fails.
        return {
            "success": True,
            "rag_status": "translation_unavailable",
            "answer": answer,
            "language": "en",
            "requested_language": output_language,
            **metadata,
            "translation_error_type": type(exc).__name__,
        }

    # 7. Return completed result.
    return {
        "success": True,
        "rag_status": "completed",
        "answer": translated_answer,
        "language": output_language,
        **metadata,
    }
