"""
=========================================================
Aloo Sahayak 2.0
Search Service
=========================================================

Handles agricultural search and follow-up API requests.

This module contains no Streamlit UI or session-state logic.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from typing import Any

from services.api import (
    APIError,
    api_post,
    get_response_data,
)
from utils.constants import SEARCH_ENDPOINTS


# ==========================================================
# Response Validation
# ==========================================================

def _parse_search_response(response) -> dict[str, Any]:
    """Parse and validate a Search API response."""

    result = get_response_data(response)

    if not isinstance(result, dict):
        raise APIError(
            "The search service returned an invalid response."
        )

    answer = (
        result.get("answer")
        or result.get("response")
        or result.get("message")
        or result.get("result")
    )

    if not answer:
        raise APIError(
            "The search service returned an empty answer."
        )

    result["answer"] = str(answer)

    if not isinstance(result.get("sources"), list):
        result["sources"] = []

    return result


# ==========================================================
# Image Preparation
# ==========================================================

def _prepare_image(image):
    """Prepare an uploaded image for multipart submission."""

    if image is None:
        return None

    filename = getattr(
        image,
        "name",
        "crop_image.jpg",
    )

    mime_type = getattr(
        image,
        "type",
        "image/jpeg",
    )

    if hasattr(image, "getvalue"):
        image_bytes = image.getvalue()
    elif hasattr(image, "read"):
        image_bytes = image.read()
    elif isinstance(image, bytes):
        image_bytes = image
    else:
        raise ValueError(
            "The supplied image has an unsupported format."
        )

    if not image_bytes:
        raise ValueError("The supplied image is empty.")

    return {
        "image": (
            filename,
            image_bytes,
            mime_type,
        )
    }


# ==========================================================
# Agricultural Search
# ==========================================================

def search(
    question: str,
    *,
    language: str = "English",
    image=None,
) -> dict[str, Any]:
    """Submit an agricultural question with an optional image."""

    clean_question = question.strip()

    if not clean_question:
        raise ValueError("A search question is required.")

    payload = {
        "question": clean_question,
        "language": language,
    }

    response = api_post(
        SEARCH_ENDPOINTS["search"],
        data=payload,
        files=_prepare_image(image),
        authenticated=True,
    )

    result = _parse_search_response(response)
    result.setdefault("question", clean_question)

    return result


# ==========================================================
# Follow-up Search
# ==========================================================

def ask_followup(
    question: str,
    *,
    conversation_history: list[dict[str, str]] | None = None,
    language: str = "English",
) -> dict[str, Any]:
    """Submit a follow-up question with conversation context."""

    clean_question = question.strip()

    if not clean_question:
        raise ValueError("A follow-up question is required.")

    clean_history = []

    for message in conversation_history or []:
        if not isinstance(message, dict):
            continue

        role = str(
            message.get("role", "assistant")
        ).lower()

        content = str(
            message.get("content")
            or message.get("message")
            or ""
        ).strip()

        if role not in {"user", "assistant"} or not content:
            continue

        clean_history.append(
            {
                "role": role,
                "content": content,
            }
        )

    response = api_post(
        SEARCH_ENDPOINTS["followup"],
        json_data={
            "question": clean_question,
            "language": language,
            "conversation_history": clean_history[-10:],
        },
        authenticated=True,
    )

    return _parse_search_response(response)