"""
=========================================================
Aloo Sahayak 2.0
Chat Box Component
=========================================================

Reusable question input for Search Mode and other
AI-assisted application pages.

This component contains no API or session-state logic.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from collections.abc import Callable

import streamlit as st


# ==========================================================
# Suggested Questions
# ==========================================================

DEFAULT_SUGGESTIONS = [
    "What causes brown spots on potato leaves?",
    "How can I prevent late blight?",
    "Which fertilizer is best for potato crops?",
]


def render_question_suggestions(
    suggestions: list[str],
    *,
    key: str,
) -> str | None:
    """Render suggested questions and return the selected one."""

    if not suggestions:
        return None

    st.caption("Suggested questions")

    columns = st.columns(
        min(len(suggestions), 3),
        gap="small",
    )

    for index, suggestion in enumerate(suggestions):
        column = columns[index % len(columns)]

        with column:
            if st.button(
                suggestion,
                key=f"{key}_suggestion_{index}",
                use_container_width=True,
            ):
                return suggestion

    return None


# ==========================================================
# Voice Input
# ==========================================================

def render_voice_action(
    *,
    key: str,
    on_voice: Callable[[], str | None] | None = None,
) -> str | None:
    """
    Render the voice-input action.

    If a callback is supplied, its returned transcription
    is returned to the parent page.
    """

    if st.button(
        "🎤 Voice Input",
        key=f"{key}_voice",
        use_container_width=True,
        disabled=on_voice is None,
        help=(
            "Speak your question."
            if on_voice is not None
            else "Voice input will be connected later."
        ),
    ):
        return on_voice() if on_voice else None

    return None


# ==========================================================
# Chat Box
# ==========================================================

def render_chat_box(
    *,
    title: str = "Ask Aloo Sahayak",
    placeholder: str = (
        "Ask about potato diseases, pests, fertilizer, "
        "treatment, or crop management..."
    ),
    key: str = "chat_box",
    suggestions: list[str] | None = None,
    on_voice: Callable[[], str | None] | None = None,
    max_characters: int = 2000,
) -> str | None:
    """
    Render a reusable question box.

    Returns:
        A submitted question, selected suggestion, voice
        transcription, or None.
    """

    st.markdown(f"### 💬 {title}")

    selected_suggestion = render_question_suggestions(
        suggestions or DEFAULT_SUGGESTIONS,
        key=key,
    )

    if selected_suggestion:
        return selected_suggestion

    with st.form(
        f"{key}_form",
        clear_on_submit=True,
        border=True,
    ):
        question = st.text_area(
            "Your question",
            placeholder=placeholder,
            height=130,
            max_chars=max_characters,
            key=f"{key}_question",
        )

        submitted = st.form_submit_button(
            "✨ Ask AI",
            type="primary",
            use_container_width=True,
        )

    voice_result = render_voice_action(
        key=key,
        on_voice=on_voice,
    )

    if voice_result:
        return voice_result.strip() or None

    if not submitted:
        return None

    cleaned_question = question.strip()

    if not cleaned_question:
        st.warning("Please enter a question before continuing.")
        return None

    return cleaned_question