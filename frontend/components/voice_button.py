"""
=========================================================
Aloo Sahayak 2.0
Voice Button Component
=========================================================

Reusable speech input and text-to-speech controls.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import streamlit as st

from services.api import APIError
from services.voice import (
    speech_to_text,
    text_to_speech,
)
from utils.helpers import notify
from utils.session import (
    get_language,
    is_voice_enabled,
)


# ==========================================================
# Voice Input
# ==========================================================

def render_voice_input(
    *,
    key: str = "voice_input",
    label: str = "Record your question",
) -> str | None:
    """
    Record and transcribe speech.

    Returns the transcription when successful.
    """

    if not is_voice_enabled():
        st.info(
            "Voice features are disabled. Enable them from Settings."
        )
        return None

    recorded_audio = st.audio_input(
        label,
        key=f"{key}_recorder",
    )

    if recorded_audio is None:
        return None

    st.audio(recorded_audio)

    if not st.button(
        "🎤 Convert Speech to Text",
        type="primary",
        use_container_width=True,
        key=f"{key}_transcribe",
    ):
        return None

    try:
        with st.spinner("Recognizing speech..."):
            transcription = speech_to_text(
                recorded_audio,
                language=get_language(),
            )
    except (APIError, ValueError) as error:
        notify(str(error), "error")
        return None

    notify("Speech converted successfully.", "success")

    return transcription


# ==========================================================
# Compact Voice Button
# ==========================================================

def render_voice_button(
    *,
    key: str = "voice_button",
) -> str | None:
    """Render a compact expandable voice-input control."""

    if not is_voice_enabled():
        st.button(
            "🎤 Voice",
            disabled=True,
            use_container_width=True,
            key=f"{key}_disabled",
            help="Enable voice features from Settings.",
        )

        return None

    with st.popover(
        "🎤 Voice",
        use_container_width=True,
    ):
        return render_voice_input(
            key=key,
            label="Record your question",
        )


# ==========================================================
# Text to Speech
# ==========================================================

def render_text_to_speech(
    text: str,
    *,
    key: str = "text_to_speech",
    label: str = "🔊 Listen to Answer",
) -> None:
    """Render a button that converts supplied text to audio."""

    if not text or not text.strip():
        return

    if not is_voice_enabled():
        return

    if not st.button(
        label,
        use_container_width=True,
        key=f"{key}_generate",
    ):
        return

    try:
        with st.spinner("Preparing audio..."):
            audio_bytes, mime_type = text_to_speech(
                text,
                language=get_language(),
            )
    except (APIError, ValueError) as error:
        notify(str(error), "error")
        return

    st.audio(
        audio_bytes,
        format=mime_type,
    )