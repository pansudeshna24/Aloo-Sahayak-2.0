"""
=========================================================
Aloo Sahayak 2.0
Voice Service
=========================================================

Handles speech-to-text and text-to-speech API requests.

This module contains no Streamlit or session-state logic.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import base64
from typing import Any

from services.api import (
    APIError,
    api_post,
    get_response_data,
)
from utils.constants import VOICE_ENDPOINTS


# ==========================================================
# Audio Preparation
# ==========================================================

def _prepare_audio(audio):
    """Prepare recorded audio for multipart upload."""

    if audio is None:
        raise ValueError("An audio recording is required.")

    filename = getattr(audio, "name", "recording.wav")
    mime_type = getattr(audio, "type", "audio/wav")

    if hasattr(audio, "getvalue"):
        audio_bytes = audio.getvalue()
    elif hasattr(audio, "read"):
        audio_bytes = audio.read()
    elif isinstance(audio, bytes):
        audio_bytes = audio
    else:
        raise ValueError(
            "The supplied audio has an unsupported format."
        )

    if not audio_bytes:
        raise ValueError("The supplied audio recording is empty.")

    return {
        "audio": (
            filename,
            audio_bytes,
            mime_type,
        )
    }


# ==========================================================
# Speech to Text
# ==========================================================

def speech_to_text(
    audio,
    *,
    language: str = "English",
) -> str:
    """Convert recorded speech into text."""

    response = api_post(
        VOICE_ENDPOINTS["speech_to_text"],
        data={"language": language},
        files=_prepare_audio(audio),
        authenticated=True,
    )

    result = get_response_data(response)

    if not isinstance(result, dict):
        raise APIError(
            "The speech-recognition service returned "
            "an invalid response."
        )

    transcription = (
        result.get("text")
        or result.get("transcription")
        or result.get("transcript")
    )

    if not transcription:
        raise APIError(
            "No speech could be recognized in the recording."
        )

    return str(transcription).strip()


# ==========================================================
# Text to Speech
# ==========================================================

def text_to_speech(
    text: str,
    *,
    language: str = "English",
    voice: str | None = None,
) -> tuple[bytes, str]:
    """
    Convert text into speech.

    Returns:
        Audio bytes and their MIME type.
    """

    clean_text = text.strip()

    if not clean_text:
        raise ValueError(
            "Text is required for speech generation."
        )

    payload: dict[str, Any] = {
        "text": clean_text,
        "language": language,
    }

    if voice:
        payload["voice"] = voice

    response = api_post(
        VOICE_ENDPOINTS["text_to_speech"],
        json_data=payload,
        authenticated=True,
    )

    content_type = response.headers.get(
        "Content-Type",
        "",
    ).split(";")[0].strip()

    if content_type.startswith("audio/"):
        return response.content, content_type

    result = get_response_data(response)

    if not isinstance(result, dict):
        raise APIError(
            "The text-to-speech service returned "
            "an invalid response."
        )

    encoded_audio = (
        result.get("audio")
        or result.get("audio_base64")
        or result.get("data")
    )

    if not encoded_audio:
        raise APIError(
            "The text-to-speech service returned no audio."
        )

    if isinstance(encoded_audio, str) and "," in encoded_audio:
        encoded_audio = encoded_audio.split(",", maxsplit=1)[1]

    try:
        audio_bytes = base64.b64decode(
            encoded_audio,
            validate=True,
        )
    except (ValueError, TypeError) as error:
        raise APIError(
            "The text-to-speech audio is invalid."
        ) from error

    mime_type = str(
        result.get("mime_type")
        or result.get("content_type")
        or "audio/mpeg"
    )

    return audio_bytes, mime_type