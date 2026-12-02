"""
=========================================================
Aloo Sahayak 2.0
Chat Routes (Search Mode)
=========================================================

Handles the Search Mode "Ask AI" endpoint.

BUG THAT WAS HERE:
    The old handler declared a Pydantic JSON body
    (ChatRequest -> {"query": str}), but views/search_mode.py
    sends a multipart/form-data request via
    api_post(..., data=payload, files=...), where payload is
    {"question": ..., "language": ...}. FastAPI can't parse
    form data into a JSON body model — that mismatch is what
    produced the UnicodeDecodeError / RequestValidationError.

FIX (v2 — matches the real search_mode.py + services/api.py):
    * Field name is "question", matching search_mode.py's
      payload key exactly. (Not "query".)
    * No chat_id is sent by the frontend, so one is created
      automatically per question — each question becomes its
      own history entry, titled from the question text.
    * Response includes "answer" and "sources" at the top
      level, since render_search_result() in search_mode.py
      reads result.get("answer") and result.get("sources", [])
      directly.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import json
import re
import time
import uuid
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.ai.core.chat_db import add_chat, add_message, get_messages
from backend.ai.core.logging_utils import (
    log_query_complete,
    log_query_start,
    log_timing,
    setup_logger,
)
from backend.services.rag_service import rag_chat

router = APIRouter(
    prefix="/api",
    tags=["Chat"],
)

chat_logger = setup_logger("chat_routes")


# Bold section headers this app's prompt uses. Matched literally
# (not a generic "**...**" pattern) so this never touches bold text
# that's part of the actual answer content, only these specific
# section labels.
_SECTION_HEADER_PATTERN = re.compile(
    r"\*\*(Disease/Topic|Symptoms|Cause|Management|Precautions):\*\*"
)


def _normalize_answer_formatting(text: str) -> str:
    """
    Guarantee a blank line before every section header, regardless
    of whether the model actually left one.

    FIX: observed output like "...Rhizoctonia solani Management:"
    — a section header glued directly onto the end of the previous
    sentence with no line break at all, not even a missing blank
    line. A prompt instruction alone can't be guaranteed to be
    followed every time by an LLM, so this enforces it in code:
    every occurrence of one of this app's known section headers
    gets exactly one blank line inserted before it (unless it's
    already at the very start of the text), and any accidental
    triple-or-more newlines get collapsed back to a clean double.
    """

    if not text:
        return text

    def _add_blank_line(match: "re.Match") -> str:
        start = match.start()
        # Already at the start of the text — nothing to separate from.
        if start == 0:
            return match.group(0)
        return "\n\n" + match.group(0)

    normalized = _SECTION_HEADER_PATTERN.sub(_add_blank_line, text)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)

    return normalized.strip()


# Mirrors utils/constants.py's LANGUAGES dict on the frontend.
# The frontend's language selector stores display labels (e.g.
# "हिन्दी"), but rag_service.py's target_language expects an
# ISO code (e.g. "hi") to match what multilingual_search() /
# translate_from_english() use internally.
LANGUAGE_NAME_TO_CODE = {
    "English": "en",
    "हिन्दी": "hi",
    "বাংলা": "bn",
    "ગુજરાતી": "gu",
    "मराठी": "mr",
    "தமிழ்": "ta",
    "తెలుగు": "te",
    "ಕನ್ನಡ": "kn",
    "ਪੰਜਾਬੀ": "pa",
    "മലയാളം": "ml",
}


def _serialize_sources(sources) -> list[dict]:
    """
    Turn rag_chat()'s sources into JSON-safe dicts.

    FIX: rag_service.py's rag_chat() actually returns `sources`
    as a plain list of filename strings (chunk["source"]), not
    LangChain document objects. The previous version assumed
    `.metadata`/`.page_content` attributes, which silently put
    the real filename in the wrong field ("page_content"
    instead of "source") for every plain string. This now
    handles both shapes correctly.
    """

    serialized = []

    for item in sources or []:
        if isinstance(item, str):
            serialized.append({"source": item, "page_content": None, "metadata": {}})
            continue

        try:
            raw_meta = getattr(item, "metadata", {}) or {}
            page_content = getattr(item, "page_content", None)
            source = raw_meta.get("source")

            safe_meta = {}
            for key, value in raw_meta.items():
                try:
                    json.dumps(value)
                    safe_meta[str(key)] = value
                except (TypeError, ValueError):
                    safe_meta[str(key)] = str(value)

        except Exception:
            source = None
            safe_meta = {}
            page_content = str(item)

        serialized.append(
            {
                "source": source,
                "page_content": page_content,
                "metadata": safe_meta,
            }
        )

    return serialized


@router.post("/chat")
async def chat(
    question: str = Form(..., description="The user's question"),
    language: str = Form("English"),
    conversation_history: Optional[str] = Form(
        None,
        description=(
            "JSON-encoded list of {role, content} dicts from earlier "
            "turns in this session, most recent last. Optional — "
            "omitting it just means the question is answered with no "
            "prior context, same as before."
        ),
    ),
    image: Optional[UploadFile] = File(
        None,
        description="Optional crop image attached to the question",
    ),
):
    """
    Answer a Search Mode question. Accepts the same
    multipart/form-data shape views/search_mode.py already
    sends (question, language, optional image), and always
    persists the turn so it shows up in History.

    NOTE: If utils/constants.py's SEARCH_ENDPOINTS["search"]
    is not "/api/chat", either update that constant to match
    this route, or change the path below (@router.post) to
    match the constant instead.
    """

    request_id = str(uuid.uuid4())[:8]
    request_start = time.perf_counter()

    try:
        log_query_start(chat_logger, request_id, question[:100])

        # Each search question gets its own chat/history entry,
        # since the frontend doesn't track a chat_id for Search Mode.
        chat_id = str(uuid.uuid4())
        add_chat(chat_id, question[:60] or "Search Question")

        effective_query = question
        image_note = None

        if image is not None:
            image_bytes = await image.read()
            image_note = f"[Image attached: {image.filename}, {len(image_bytes)} bytes]"
            effective_query = f"{image_note}\n{question}"

        # FIX (v3): the old "IMPORTANT: Respond in {language}" text-append
        # hack never had anywhere to plug in — rag_service.py's rag_chat()
        # took no language parameter and auto-detected output language
        # from the query text alone (visible in your logs as
        # "Detected Language: en"). Now that rag_chat() accepts an actual
        # target_language override, pass the dropdown's selection through
        # properly instead. "English" (or unrecognized) means "don't
        # override — use auto-detection" (preserves old default behavior).
        target_language_code = LANGUAGE_NAME_TO_CODE.get(language)
        if target_language_code == "en":
            target_language_code = None

        # FIX (v3): parse the optional conversation history. Invalid or
        # missing JSON just means "no history" rather than an error —
        # this must never break a question that has no history to send.
        parsed_history = None
        if conversation_history:
            try:
                candidate = json.loads(conversation_history)
                if isinstance(candidate, list):
                    parsed_history = [
                        turn for turn in candidate
                        if isinstance(turn, dict) and turn.get("content")
                    ]
            except (TypeError, ValueError):
                parsed_history = None

        add_message(
            chat_id,
            "user",
            question if image is None else f"{question}\n{image_note}",
            metadata={"has_image": image is not None},
        )

        chain_start = time.perf_counter()
        result = rag_chat(
            effective_query,
            target_language=target_language_code,
            conversation_history=parsed_history,
        )
        chain_elapsed = time.perf_counter() - chain_start

        log_timing(
            chat_logger,
            "RAG_CHAIN_INVOCATION",
            {"duration_ms": round(chain_elapsed * 1000, 2)},
        )

        ai_response = result.get("answer", "") if isinstance(result, dict) else str(result)
        ai_response = _normalize_answer_formatting(ai_response)
        source_docs = result.get("sources", []) if isinstance(result, dict) else []
        confidence = result.get("confidence", 0) if isinstance(result, dict) else 0

        serialized_sources = _serialize_sources(source_docs)

        add_message(
            chat_id,
            "assistant",
            ai_response,
            metadata={"source_documents": serialized_sources},
        )

        total_time = time.perf_counter() - request_start
        log_query_complete(chat_logger, request_id, total_time, "SUCCESS")

        return {
            "chat_id": chat_id,
            "question": question,
            # render_search_result() reads these two directly:
            "answer": ai_response,
            "sources": serialized_sources,
            "confidence": confidence,
            "language": language,
            "timings": {"total_ms": round(total_time * 1000, 2)},
        }

    except HTTPException:
        raise
    except Exception as e:
        total_time = time.perf_counter() - request_start
        log_query_complete(chat_logger, request_id, total_time, f"FAILED: {type(e).__name__}")
        chat_logger.error(f"Error in /api/chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))