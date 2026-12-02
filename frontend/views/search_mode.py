
"""
=========================================================
Aloo Sahayak 2.0
Search Mode Page
=========================================================

Features:
- Multilingual UI
- Separate UI language and AI answer language
- Optional crop image upload
- Multipart API submission
- Conversation continuation
- Follow-up questions with recent chat context
- Conversation history rendering
- Source rendering
- Response confidence display
- Safe input clearing without deleting conversation history

Backend contract:
POST SEARCH_ENDPOINTS["search"]

multipart/form-data:
    question
    language
    conversation_history (optional JSON string)
    image (optional uploaded file)

=========================================================
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlparse

import streamlit as st

from components.image_preview import render_image_preview
from components.upload_box import render_upload_box

from services.api import (
    APIError,
    api_post,
    get_response_data,
)

from utils.constants import (
    SEARCH_ENDPOINTS,
    SESSION_KEYS,
)

from utils.helpers import (
    notify,
    render_html,
)

from utils.i18n import t

from utils.session import (
    get_current_chat,
    reset_search,
    set_uploaded_image,
)


# =========================================================
# WIDGET VERSIONING
# =========================================================

_WIDGET_VERSION_KEY = "search_widget_version"


def _widget_version() -> int:
    return int(
        st.session_state.get(
            _WIDGET_VERSION_KEY,
            0,
        )
    )


def _bump_widget_version() -> None:
    st.session_state[_WIDGET_VERSION_KEY] = (
        _widget_version() + 1
    )


def _clear_inputs_for_next_question() -> None:
    """
    Clear only transient input widgets.

    Conversation history is deliberately preserved.
    """

    set_uploaded_image(None)

    st.session_state[
        SESSION_KEYS["search_result"]
    ] = None

    _bump_widget_version()


def _start_new_conversation() -> None:
    """
    Explicitly reset the current Search Mode conversation.

    Saved historical records are not deleted by this function.
    """

    reset_search()

    set_uploaded_image(None)

    st.session_state[
        SESSION_KEYS["search_result"]
    ] = None

    _bump_widget_version()


# =========================================================
# TRANSLATION HELPER
# =========================================================

def _tr(
    key: str,
    default: str,
    **kwargs,
) -> str:
    """
    Return translated text or a safe English fallback.
    """

    try:

        translated = t(
            key,
            **kwargs,
        )

        if (
            isinstance(translated, str)
            and translated
            and translated != key
        ):
            return translated

    except Exception:
        pass

    return default


# =========================================================
# LANGUAGE HELPER
# =========================================================

def _get_answer_language() -> str:
    """
    Return the selected AI response language.

    UI language and answer language are independent.
    """

    language = st.session_state.get(
        "answer_language",
        "English",
    )

    if not isinstance(language, str) or not language.strip():
        return "English"

    return language.strip()


# =========================================================
# IMAGE VALIDATION AND PREPARATION
# =========================================================

def _prepare_image_file(image):
    """
    Prepare a Streamlit UploadedFile for multipart upload.

    Expected format:

        {
            "image": (
                filename,
                image_bytes,
                mime_type
            )
        }

    No image means no multipart image field.
    """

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

    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
    }

    if mime_type not in allowed_types:
        raise ValueError(
            "Unsupported image format. "
            "Please upload JPG, JPEG, PNG or WEBP."
        )

    if hasattr(image, "getvalue"):
        image_bytes = image.getvalue()

    elif hasattr(image, "read"):
        image_bytes = image.read()

    else:
        raise ValueError(
            "The uploaded image could not be read."
        )

    if not image_bytes:
        raise ValueError(
            "The uploaded image is empty."
        )

    return {
        "image": (
            filename,
            image_bytes,
            mime_type,
        )
    }


# =========================================================
# CONVERSATION HISTORY
# =========================================================

def _get_recent_history() -> list[dict]:
    """
    Return the last six conversation messages.

    The history is sent before the new user message is
    appended, preventing duplicate submission.
    """

    history = get_current_chat()

    if not isinstance(history, list):
        return []

    valid_messages = []

    for message in history:

        if not isinstance(message, dict):
            continue

        role = message.get("role")

        content = message.get("content")

        if role not in ("user", "assistant"):
            continue

        if content is None:
            continue

        valid_messages.append({
            "role": role,
            "content": str(content),
        })

    return valid_messages[-6:]


# =========================================================
# API REQUEST
# =========================================================

def _submit_search(
    question: str,
    image=None,
) -> dict[str, Any]:
    """
    Submit a Search Mode request.

    Uses multipart/form-data to match the backend
    FastAPI /api/chat endpoint.
    """

    clean_question = (
        question.strip()
        if isinstance(question, str)
        else ""
    )

    if not clean_question:
        raise ValueError(
            _tr(
                "search.errors.empty_question",
                "Please enter a question before asking the AI.",
            )
        )

    # -----------------------------------------------------
    # Conversation Context
    # -----------------------------------------------------

    recent_history = _get_recent_history()

    # -----------------------------------------------------
    # Multipart Payload
    # -----------------------------------------------------

    payload = {
        "question": clean_question,
        "language": _get_answer_language(),
    }

    if recent_history:

        payload["conversation_history"] = json.dumps(
            recent_history,
            ensure_ascii=False,
        )

    # -----------------------------------------------------
    # Optional Image
    # -----------------------------------------------------

    files = _prepare_image_file(image)

    # -----------------------------------------------------
    # Backend Request
    # -----------------------------------------------------

    response = api_post(
        SEARCH_ENDPOINTS["search"],
        data=payload,
        files=files,
        authenticated=True,
    )

    # -----------------------------------------------------
    # Extract Response
    # -----------------------------------------------------

    result = get_response_data(response)

    if not isinstance(result, dict):

        raise APIError(
            _tr(
                "search.errors.invalid_response",
                "The search service returned an invalid response.",
            )
        )

    # -----------------------------------------------------
    # Extract Answer
    # -----------------------------------------------------

    answer = (
        result.get("answer")
        or result.get("response")
        or result.get("result")
        or ""
    )

    if not isinstance(answer, str):
        answer = str(answer)

    if not answer.strip():

        raise APIError(
            "The search service returned an empty answer. "
            "Please try again."
        )

    result["question"] = clean_question
    result["answer"] = answer.strip()

    # -----------------------------------------------------
    # Normalize Sources
    # -----------------------------------------------------

    sources = result.get("sources")

    if not isinstance(sources, list):
        sources = []

    result["sources"] = sources

    return result


# =========================================================
# SAVE SEARCH RESULT
# =========================================================

def _save_search_result(
    result: dict[str, Any],
) -> None:
    """
    Save the latest answer and append it to the active
    Search Mode conversation.
    """

    if not isinstance(result, dict):
        raise ValueError(
            "Cannot save an invalid search result."
        )

    current_chat = get_current_chat()

    if not isinstance(current_chat, list):
        current_chat = []

    chat_history = current_chat.copy()

    # -----------------------------------------------------
    # User Message
    # -----------------------------------------------------

    chat_history.append({
        "role": "user",
        "content": result.get(
            "question",
            "",
        ),
    })

    # -----------------------------------------------------
    # Assistant Message
    # -----------------------------------------------------

    chat_history.append({
        "role": "assistant",
        "content": result.get(
            "answer",
            "",
        ),
        "sources": result.get(
            "sources",
            [],
        ),
        "confidence": result.get(
            "confidence",
        ),
    })

    # -----------------------------------------------------
    # Update Session State
    # -----------------------------------------------------

    st.session_state[
        SESSION_KEYS["search_result"]
    ] = result

    st.session_state[
        SESSION_KEYS["current_chat"]
    ] = chat_history


# =========================================================
# PAGE HEADER
# =========================================================

def render_search_header() -> None:
    """
    Render the Search Mode heading.
    """

    title = _tr(
        "search.title",
        "Image Analyzer",
    )

    subtitle = _tr(
        "search.subtitle",
        (
            "Analyze potato crop images to identify diseases, "
            "pests, and possible treatments."
        ),
    )

    # Escape translated text before inserting it into HTML.
    from html import escape

    safe_title = escape(title)
    safe_subtitle = escape(subtitle)

    render_html(
        f"""
        <div style="margin-bottom:1.25rem;">

            <h1 style="margin-bottom:0.3rem;">
                🖼️ {safe_title}
            </h1>

            <p style="
                font-size:1rem;
                opacity:0.75;
                margin:0;
            ">
                {safe_subtitle}
            </p>

        </div>
        """
    )


# =========================================================
# QUESTION INPUT
# =========================================================

def render_question_input() -> tuple[str, bool]:
    """
    Render the question input and Ask AI button.

    Returns:
        question, submitted
    """

    section_title = _tr(
        "search.analyze_crop",
        "Analyze Your Crop",
    )

    question_label = _tr(
        "search.question_label",
        "Your question",
    )

    question_placeholder = _tr(
        "search.question_placeholder",
        (
            "Example: Why are brown spots appearing "
            "on my potato leaves?"
        ),
    )

    ask_button = _tr(
        "search.ask_ai",
        "Ask AI",
    )

    voice_button = _tr(
        "search.voice",
        "Voice",
    )

    voice_help = _tr(
        "search.voice_coming_soon",
        "Voice input is not available yet.",
    )

    st.markdown(
        f"### 🖼️ {section_title}"
    )

    question = st.text_area(
        question_label,
        placeholder=question_placeholder,
        height=130,
        key=(
            f"search_question_input_"
            f"{_widget_version()}"
        ),
    )

    action_column, voice_column = st.columns(
        [4, 1],
        vertical_alignment="bottom",
    )

    with action_column:

        submitted = st.button(
            f"✨ {ask_button}",
            type="primary",
            use_container_width=True,
            key="search_submit",
        )

    with voice_column:

        st.button(
            f"🎤 {voice_button}",
            use_container_width=True,
            key="search_voice",
            disabled=True,
            help=voice_help,
        )

    return question, submitted


# =========================================================
# SOURCE URL VALIDATION
# =========================================================

def _is_safe_source_url(url: Any) -> bool:
    """
    Allow only HTTP and HTTPS source links.
    """

    if not isinstance(url, str):
        return False

    try:

        parsed = urlparse(url.strip())

        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.netloc)
        )

    except Exception:
        return False


# =========================================================
# SOURCES
# =========================================================

def _render_sources(
    sources: list,
) -> None:
    """
    Display source documents returned by the backend.
    """

    if not sources:
        return

    sources_title = _tr(
        "search.sources",
        "Sources",
    )

    source_default = _tr(
        "search.source",
        "Source",
    )

    with st.expander(
        f"📚 {sources_title}",
        expanded=False,
    ):

        for index, source in enumerate(
            sources,
            start=1,
        ):

            # -------------------------------------------------
            # String Source
            # -------------------------------------------------

            if isinstance(source, str):

                st.write(
                    f"{index}. {source}"
                )

                continue

            # -------------------------------------------------
            # Dictionary Source
            # -------------------------------------------------

            if not isinstance(source, dict):
                continue

            title = (
                source.get("title")
                or source.get("name")
                or source.get("source")
                or f"{source_default} {index}"
            )

            title = str(title)

            url = source.get("url")

            # -------------------------------------------------
            # Clickable URL
            # -------------------------------------------------

            if _is_safe_source_url(url):

                st.markdown(
                    f"{index}. [{title}]({url})"
                )

            else:

                st.write(
                    f"{index}. {title}"
                )


# =========================================================
# RESPONSE CONFIDENCE
# =========================================================

def _render_confidence(
    confidence: Any,
) -> None:
    """
    Display response confidence when the backend supplies it.

    This value is not assumed to be a calibrated probability.
    """

    if confidence is None:
        return

    try:

        value = float(confidence)

        if 0 <= value <= 1:
            value *= 100

        if not 0 <= value <= 100:
            return

        label = _tr(
            "search.response_confidence",
            "Response confidence",
        )

        st.caption(
            f"{label}: {value:.1f}%"
        )

    except (TypeError, ValueError):
        return


# =========================================================
# CONVERSATION THREAD
# =========================================================

def render_conversation() -> None:
    """
    Render the active conversation.

    Supports:
        user messages
        assistant messages
        source lists
        response confidence
    """

    chat_history = get_current_chat()

    if not isinstance(chat_history, list):
        return

    if not chat_history:
        return

    for message in chat_history:

        if not isinstance(message, dict):
            continue

        role = message.get(
            "role",
            "assistant",
        )

        if role not in ("user", "assistant"):
            role = "assistant"

        with st.chat_message(role):

            content = message.get(
                "content",
                "",
            )

            if content:
                st.markdown(
                    str(content)
                )

            if role == "assistant":

                _render_confidence(
                    message.get("confidence")
                )

                sources = message.get(
                    "sources",
                    [],
                )

                if isinstance(sources, list):
                    _render_sources(sources)

    st.divider()


# =========================================================
# IMAGE UPLOAD SECTION
# =========================================================

def render_image_upload_section():
    """
    Render the image upload component and image preview.

    Returns:
        Uploaded image or None.
    """

    upload_caption = _tr(
        "search.image_attached",
        "Image attached to your question",
    )

    uploaded_image = render_upload_box(
        key=(
            f"search_crop_image_"
            f"{_widget_version()}"
        ),
        allow_camera=True,
    )

    if uploaded_image is not None:

        render_image_preview(
            uploaded_image,
            key="search_image_preview",
            caption=upload_caption,
        )

    return uploaded_image


# =========================================================
# NEW CONVERSATION BUTTON
# =========================================================

def _render_new_conversation_button() -> None:
    """
    Render New Conversation only when a conversation exists.
    """

    label = _tr(
        "search.new_conversation",
        "New Conversation",
    )

    if st.button(
        f"🗑️ {label}",
        use_container_width=True,
        key="search_new_conversation",
    ):

        _start_new_conversation()

        st.rerun()


# =========================================================
# SEARCH SUBMISSION
# =========================================================

def _handle_search_submission(
    question: str,
    uploaded_image=None,
) -> None:
    """
    Validate, submit and save a Search Mode request.
    """

    if not question or not question.strip():

        notify(
            _tr(
                "search.errors.empty_question",
                "Please enter a question before asking the AI.",
            ),
            "warning",
        )

        return

    loading_message = _tr(
        "search.loading",
        "Searching agricultural knowledge...",
    )

    success_message = _tr(
        "search.success",
        "Answer generated successfully.",
    )

    try:

        with st.spinner(loading_message):

            result = _submit_search(
                question=question,
                image=uploaded_image,
            )

            _save_search_result(result)

        notify(
            success_message,
            "success",
        )

        # Clear only the current input widgets.
        # Keep conversation history for follow-up questions.
        _clear_inputs_for_next_question()

        st.rerun()

    except (APIError, ValueError) as error:

        notify(
            str(error),
            "error",
        )

    except Exception as error:

        # Keep technical details in the server console.
        print(
            "\n"
            + "=" * 70
        )

        print(
            "[Search Mode Error]"
        )

        print(
            "=" * 70
        )

        print(
            f"Error Type: {type(error).__name__}"
        )

        print(
            f"Error Message: {error}"
        )

        print(
            "=" * 70
            + "\n"
        )

        notify(
            _tr(
                "search.errors.unexpected",
                (
                    "Unable to generate an answer right now. "
                    "Please try again."
                ),
            ),
            "error",
        )


# =========================================================
# MAIN PAGE
# =========================================================

def render_page() -> None:
    """
    Render the complete Search Mode page.
    """

    # -----------------------------------------------------
    # Header
    # -----------------------------------------------------

    render_search_header()

    # -----------------------------------------------------
    # Existing Conversation
    # -----------------------------------------------------

    conversation_exists = bool(
        get_current_chat()
    )

    if conversation_exists:

        render_conversation()

        _render_new_conversation_button()

        continue_analysis = _tr(
            "search.continue_analysis",
            "Continue Analysis",
        )

        st.markdown(
            f"### 💬 {continue_analysis}"
        )

    # -----------------------------------------------------
    # Image + Question Layout
    # -----------------------------------------------------

    upload_column, question_column = st.columns(
        [1, 1.35],
        gap="large",
    )

    with upload_column:

        uploaded_image = (
            render_image_upload_section()
        )

    with question_column:

        question, submitted = (
            render_question_input()
        )

    # -----------------------------------------------------
    # Submit Check
    # -----------------------------------------------------

    if not submitted:
        return

    # -----------------------------------------------------
    # Backend Submission
    # -----------------------------------------------------

    _handle_search_submission(
        question=question,
        uploaded_image=uploaded_image,
    )


# =========================================================
# STREAMLIT ENTRY POINT
# =========================================================

if __name__ == "__main__":
    render_page()
