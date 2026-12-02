"""
Aloo Sahayak 2.0 - Follow-up RAG Chat Component.

Displays the current chat and sends follow-up questions to the active
FastAPI chat endpoint. The backend persists messages and supplies RAG
answers and source documents.

This component does not run CNN or Dynamic CoT diagnosis.
"""
from __future__ import annotations

from typing import Any, Optional
from urllib.parse import quote

import streamlit as st

from components.source_card import render_sources
from services.api import APIError, api_post, get_response_data
from services.diagnosis import create_diagnosis_chat
from utils.constants import FOLLOWUP_ENDPOINTS
from utils.helpers import notify
from utils.i18n import get_current_locale, t
from utils.session import get_current_chat


# ============================================================
# TRANSLATED UI TEXT
# ============================================================

def _ui(key: str, default: str) -> str:
    """Translate fixed UI text while retaining a safe fallback."""
    try:
        value = t(key, default=default)
        return str(value) if value is not None else default
    except Exception:
        return default


# ============================================================
# ACTIVE CHAT HELPERS
# ============================================================

def _active_chat_id() -> Optional[str]:
    """
    Resolve the active backend chat ID.

    Dynamic CoT + CNN stores the chat ID in
    dynamic_cot_cnn_chat_id. Other pages may use one of the
    compatibility keys below.
    """
    for key in (
        "dynamic_cot_cnn_chat_id",
        "current_chat_id",
        "chat_id",
        "active_chat_id",
    ):
        value = st.session_state.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()

    current = st.session_state.get("current_chat")
    if isinstance(current, dict):
        value = (
            current.get("id")
            or current.get("chat_id")
            or current.get("session_id")
        )
        return str(value).strip() if value is not None else None

    if isinstance(current, str) and current.strip():
        return current.strip()

    return None


def _ensure_active_chat_id() -> str:
    """Return the active chat ID, creating a chat only when necessary."""
    chat_id = _active_chat_id()
    if chat_id:
        return chat_id

    chat_id = create_diagnosis_chat(name="Potato Disease Follow-up")
    if not chat_id:
        raise APIError(
            _ui(
                "followup.chat_id_missing",
                "Unable to initialize the conversation.",
            )
        )

    chat_id = str(chat_id).strip()
    if not chat_id:
        raise APIError(
            _ui(
                "followup.chat_id_missing",
                "Unable to initialize the conversation.",
            )
        )

    # Keep the established keys synchronized for the diagnostic workflow
    # and existing chat components.
    st.session_state["dynamic_cot_cnn_chat_id"] = chat_id
    st.session_state["current_chat_id"] = chat_id
    return chat_id


# ============================================================
# MESSAGE HELPERS
# ============================================================

def _message_content(message: dict[str, Any]) -> str:
    """Extract message text from supported backend/local formats."""
    value = (
        message.get("content")
        or message.get("message")
        or message.get("answer")
        or message.get("ai_response")
        or ""
    )
    return str(value).strip()


def _message_role(message: dict[str, Any]) -> str:
    """Map backend role labels to Streamlit's user/assistant roles."""
    role = str(
        message.get("role")
        or message.get("sender")
        or message.get("type")
        or "assistant"
    ).strip().lower()

    if role in {"user", "human"}:
        return "user"

    return "assistant"


def _normalise_sources(value: Any) -> list:
    """Normalize source_documents/sources response variants."""
    if isinstance(value, list):
        return value

    if isinstance(value, dict):
        for key in ("source_documents", "sources", "documents", "items"):
            nested = value.get(key)
            if isinstance(nested, list):
                return nested

    return []


def _append_message(
    role: str,
    content: str,
    sources: Optional[list] = None,
) -> None:
    """
    Append a message to the local session history.

    get_current_chat() is expected to return the mutable current-chat
    list used by the rest of the frontend. Do not silently create a
    detached list because it would disappear on the next rerun.
    """
    history = get_current_chat()
    if not isinstance(history, list):
        raise APIError(
            _ui(
                "followup.history_unavailable",
                "The local conversation history is unavailable.",
            )
        )

    item = {"role": role, "content": content}
    if sources:
        item["sources"] = sources
    history.append(item)


# ============================================================
# FOLLOW-UP RAG REQUEST
# ============================================================

def _submit_followup(question: str, chat_id: str) -> dict[str, Any]:
    """
    Send a follow-up question to the active persisted chat.

    Expected request body for the current MessageCreate contract:
        {
            "content": "<question>",
            "language": "<locale code>"
        }

    The endpoint is configured in FOLLOWUP_ENDPOINTS["send"].
    The backend is responsible for loading persisted chat history,
    invoking RAG, persisting the response, and returning sources.
    """
    if not isinstance(question, str) or not question.strip():
        raise APIError(
            _ui("followup.enter_question", "Please enter a question.")
        )

    if not isinstance(chat_id, str) or not chat_id.strip():
        raise APIError(
            _ui("followup.chat_id_missing", "Unable to initialize the conversation.")
        )

    endpoint_template = FOLLOWUP_ENDPOINTS.get("send")
    if not isinstance(endpoint_template, str) or not endpoint_template:
        raise APIError(
            _ui(
                "followup.endpoint_missing",
                "The follow-up chat endpoint is not configured.",
            )
        )

    # Quote the path component so special characters cannot alter the URL.
    safe_chat_id = quote(chat_id.strip(), safe="")
    try:
        endpoint = endpoint_template.format(chat_id=safe_chat_id)
    except (KeyError, ValueError) as exc:
        raise APIError(
            _ui(
                "followup.endpoint_invalid",
                "The follow-up chat endpoint configuration is invalid.",
            )
        ) from exc

    payload = {
        "content": question.strip(),
        # Backend receives a stable BCP-47-style locale code, not a UI label.
        "language": get_current_locale(),
    }

    response = api_post(
        endpoint,
        json_data=payload,
        authenticated=True,
    )
    result = get_response_data(response)

    if not isinstance(result, dict):
        raise APIError(
            _ui(
                "followup.invalid_response",
                "The follow-up service returned an invalid response.",
            )
        )

    if result.get("success") is False:
        detail = (
            result.get("message")
            or result.get("detail")
            or result.get("error")
        )
        # Do not expose provider payloads or secrets in the UI.
        safe_detail = str(detail).strip() if isinstance(detail, str) else ""
        raise APIError(
            safe_detail
            or _ui(
                "followup.service_unavailable",
                "The knowledge service is temporarily unavailable.",
            )
        )

    answer = (
        result.get("ai_response")
        or result.get("answer")
        or result.get("response")
        or result.get("message")
    )
    if not isinstance(answer, str) or not answer.strip():
        raise APIError(
            _ui(
                "followup.empty_answer",
                "The knowledge service returned an empty answer.",
            )
        )

    sources = _normalise_sources(
        result.get("source_documents")
        or result.get("sources")
        or result.get("documents")
    )

    normalized_result = dict(result)
    normalized_result["answer"] = answer.strip()
    normalized_result["sources"] = sources
    return normalized_result


# ============================================================
# MESSAGE RENDERING
# ============================================================

def _render_message(message: dict[str, Any]) -> None:
    """Render a single chat message and its citations."""
    role = _message_role(message)
    content = _message_content(message)

    if not content:
        return

    avatar = "👤" if role == "user" else "🥔"
    with st.chat_message(role, avatar=avatar):
        st.markdown(content)

        sources = _normalise_sources(
            message.get("sources")
            or message.get("source_documents")
        )
        if role == "assistant" and sources:
            render_sources(
                sources,
                title=_ui(
                    "followup.answer_sources",
                    "Answer Sources",
                ),
                expanded=False,
            )


def render_chat_history(messages: Optional[list] = None) -> None:
    """Render local conversation history."""
    conversation = (
        messages if messages is not None else get_current_chat()
    )

    if not isinstance(conversation, list) or not conversation:
        st.info(
            _ui(
                "followup.empty_history",
                "Ask a follow-up question to continue the conversation.",
            )
        )
        return

    for message in conversation:
        if isinstance(message, dict):
            _render_message(message)


# ============================================================
# PUBLIC COMPONENT
# ============================================================

def render_followup_chat(
    *,
    title: str = "Follow-up Chat",
    placeholder: str = "Ask a follow-up question...",
    key: str = "followup_chat_input",
) -> None:
    """
    Render the follow-up conversation and input.

    Call this after the final diagnosis result is available. The
    caller remains responsible for deciding when the chat is visible.
    """
    display_title = (
        _ui("followup.title", title)
        if title == "Follow-up Chat"
        else title
    )
    display_placeholder = (
        _ui("followup.placeholder", placeholder)
        if placeholder == "Ask a follow-up question..."
        else placeholder
    )

    st.markdown(f"### 💬 {display_title}")
    render_chat_history()

    question = st.chat_input(display_placeholder, key=key)
    if question is None:
        return

    question = question.strip()
    if not question:
        notify(
            _ui(
                "followup.enter_question",
                "Please enter a question.",
            ),
            "warning",
        )
        return

    try:
        with st.spinner(
            _ui(
                "followup.retrieving",
                "Searching the potato knowledge base...",
            )
        ):
            chat_id = _ensure_active_chat_id()
            result = _submit_followup(question, chat_id)

    except APIError as exc:
        notify(
            getattr(exc, "message", None) or str(exc),
            "error",
        )
        return

    except Exception:
        # Keep internal exception details, tokens and provider responses
        # out of the farmer-facing interface.
        notify(
            _ui(
                "followup.prepare_error",
                "Unable to prepare the follow-up answer. Please try again.",
            ),
            "error",
        )
        return

    # Update local display only after the backend returns a valid answer.
    # The backend has already persisted both messages on this endpoint.
    try:
        _append_message("user", question)
        _append_message(
            "assistant",
            result["answer"],
            result.get("sources"),
        )
    except APIError as exc:
        # Backend success must not be reported as a failed RAG request.
        # Show the answer immediately even if local session history failed.
        st.warning(str(exc))
        with st.chat_message("user", avatar="👤"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🥔"):
            st.markdown(result["answer"])
            if result.get("sources"):
                render_sources(
                    result["sources"],
                    title=_ui("followup.answer_sources", "Answer Sources"),
                    expanded=False,
                )
        return

    st.rerun()
