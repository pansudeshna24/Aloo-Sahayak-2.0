
"""
FastAPI routes for the workbook-driven potato Dynamic CoT system.

Dynamic CoT runs independently of CNN inference.

The Excel knowledge base is loaded once and shared.
Each diagnostic session owns its own DynamicCOTEngine instance.

Endpoints:
    GET    /diagnosis/
    POST   /diagnosis/sessions
    GET    /diagnosis/sessions/{session_id}
    POST   /diagnosis/sessions/{session_id}/answers
    POST   /diagnosis/sessions/{session_id}/image
    GET    /diagnosis/sessions/{session_id}/result
    DELETE /diagnosis/sessions/{session_id}
"""

from __future__ import annotations

import threading
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import (
    APIRouter,
    Body,
    HTTPException,
    UploadFile,
    File,
)
from pydantic import BaseModel, Field

from backend.dynamic_cot.engine import DynamicCOTEngine
from backend.dynamic_cot.knowledge_base import KnowledgeBase


router = APIRouter(
    prefix="/diagnosis",
    tags=["Dynamic Potato Diagnosis"],
)


# ============================================================
# SHARED KNOWLEDGE BASE
# ============================================================

_knowledge_base = None
_knowledge_base_lock = threading.Lock()


def get_knowledge_base() -> KnowledgeBase:
    """Load the workbook once and reuse the knowledge base."""

    global _knowledge_base

    if _knowledge_base is None:
        with _knowledge_base_lock:
            if _knowledge_base is None:
                try:
                    _knowledge_base = KnowledgeBase()

                except Exception as exc:
                    raise HTTPException(
                        status_code=500,
                        detail=(
                            "Could not load Dynamic CoT knowledge base: "
                            f"{str(exc)}"
                        ),
                    ) from exc

    return _knowledge_base


# ============================================================
# SESSION STORAGE
# ============================================================

_sessions: Dict[str, DynamicCOTEngine] = {}

_sessions_lock = threading.RLock()


def _get_engine(session_id: str) -> DynamicCOTEngine:
    """Retrieve an existing diagnostic session."""

    engine = _sessions.get(session_id)

    if engine is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "Diagnostic session not found. "
                "Please start a new diagnostic session."
            ),
        )

    return engine


# ============================================================
# RESPONSE BUILDER
# ============================================================

def _build_session_response(
    engine: DynamicCOTEngine,
) -> dict:
    """
    Build a consistent API response.

    next_prompt() is called only once per response.
    """

    prompt = engine.next_prompt()

    result = engine.get_result()

    completed = result is not None

    return {
        "success": True,
        "session_id": engine.session_id,
        "completed": completed,
        "current_step": engine.step,
        "prompt": prompt,
        "result": result,
    }


# ============================================================
# REQUEST SCHEMA
# ============================================================

class StartSessionRequest(BaseModel):
    language: str = Field(
        default="en",
        description="Farmer-facing language name or code (for example: Hindi or hi).",
    )


class SubmitAnswerRequest(BaseModel):

    answer: Any = Field(
        ...,
        description=(
            "Answer to the current diagnostic question. "
            "For multiple plant parts, provide a list or "
            "comma-separated string."
        ),
    )


# ============================================================
# ROUTE STATUS
# ============================================================

@router.get("/")
def diagnosis_route_status():

    return {
        "success": True,
        "message": "Dynamic CoT diagnosis API is working.",
        "engine": "DynamicCOTEngine",
        "knowledge_base": "Excel workbook",
        "cnn_independent": True,
        "workflow": [
            "Wilting condition",
            "Growth condition",
            "Route selection",
            "Affected plant parts",
            "General symptom questions",
            "Optional image input",
            "Adaptive disease-specific questions",
            "Final diagnostic result",
        ],
    }


# ============================================================
# START DIAGNOSTIC SESSION
# ============================================================

@router.post("/sessions")
def start_diagnostic_session(
    request: Optional[StartSessionRequest] = Body(default=None),
):
    """Start a session; omitted language keeps the existing English default."""
    try:
        kb = get_knowledge_base()
        engine = DynamicCOTEngine(kb)
        engine.set_language(request.language if request else "en")

        with _sessions_lock:

            _sessions[engine.session_id] = engine

            response = _build_session_response(engine)

        return response

    except HTTPException:
        raise

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not start Dynamic CoT session: "
                f"{str(exc)}"
            ),
        ) from exc


# ============================================================
# GET SESSION STATE
# ============================================================

@router.get("/sessions/{session_id}")
def get_diagnostic_session(session_id: str):

    with _sessions_lock:

        engine = _get_engine(session_id)

        try:
            return _build_session_response(engine)

        except Exception as exc:

            raise HTTPException(
                status_code=500,
                detail=(
                    "Could not retrieve diagnostic session: "
                    f"{str(exc)}"
                ),
            ) from exc


# ============================================================
# SUBMIT ANSWER
# ============================================================

@router.post("/sessions/{session_id}/answers")
def submit_diagnostic_answer(
    session_id: str,
    request: SubmitAnswerRequest,
):

    with _sessions_lock:

        engine = _get_engine(session_id)

        try:

            if engine.get_result() is not None:

                raise HTTPException(
                    status_code=409,
                    detail=(
                        "This diagnostic session is already complete. "
                        "Start a new session."
                    ),
                )

            current_prompt = engine.next_prompt()

            if not current_prompt:

                raise HTTPException(
                    status_code=500,
                    detail=(
                        "The diagnostic engine did not return "
                        "the current question."
                    ),
                )

            if current_prompt.get("kind") == "done":

                return _build_session_response(engine)

            # Step 6 is the optional image-evidence step.
            # Accept "skip" through the JSON endpoint; actual image
            # uploads must use the multipart /image endpoint.
            if current_prompt.get("step") == 6:
                answer_text = (
                    request.answer.strip().casefold()
                    if isinstance(request.answer, str)
                    else ""
                )

                if answer_text == "skip":
                    # The current DynamicCOTEngine handles the optional
                    # image step through its existing submit() method.
                    # Its own workflow tests use engine.submit("skip").
                    engine.submit("skip")
                    return _build_session_response(engine)

                raise HTTPException(
                    status_code=400,
                    detail=(
                        "This is the optional image-upload step. "
                        "Upload an image using POST "
                        "/diagnosis/sessions/{session_id}/image, "
                        "or submit the answer 'skip' to continue "
                        "without an image."
                    ),
                )

            engine.submit(request.answer)

            return _build_session_response(engine)

        except HTTPException:
            raise

        except ValueError as exc:

            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc

        except Exception as exc:

            raise HTTPException(
                status_code=500,
                detail=(
                    "Could not process diagnostic answer: "
                    f"{str(exc)}"
                ),
            ) from exc


# ============================================================
# OPTIONAL IMAGE UPLOAD
# ============================================================

@router.post("/sessions/{session_id}/image")
async def upload_diagnostic_image(
    session_id: str,
    image: UploadFile = File(...),
):
    """
    Accept an optional farmer image at the image-evidence step.

    The image is passed to the engine as supporting input.
    This endpoint does not execute CNN inference.

    The current engine may report that no image classifier
    is connected. That is not treated as a diagnosis.
    """

    allowed_types = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
    }

    if image.content_type not in allowed_types:

        raise HTTPException(
            status_code=415,
            detail=(
                "Unsupported image format. "
                "Upload JPG, JPEG, PNG or WEBP."
            ),
        )

    image_bytes = await image.read(10 * 1024 * 1024 + 1)

    if not image_bytes:

        raise HTTPException(
            status_code=400,
            detail="The uploaded image is empty.",
        )

    if len(image_bytes) > 10 * 1024 * 1024:

        raise HTTPException(
            status_code=413,
            detail="Image size cannot exceed 10 MB.",
        )

    suffix = allowed_types[image.content_type]

    temp_path = None

    try:

        with _sessions_lock:

            engine = _get_engine(session_id)

            if engine.get_result() is not None:

                raise HTTPException(
                    status_code=409,
                    detail=(
                        "The diagnostic session is already complete."
                    ),
                )

            current_prompt = engine.next_prompt()

            if not current_prompt:

                raise HTTPException(
                    status_code=500,
                    detail="Could not retrieve the current prompt.",
                )

            if current_prompt.get("step") != 6:

                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Image upload is only accepted "
                        "at the optional image-evidence step."
                    ),
                )

            with tempfile.NamedTemporaryFile(
                suffix=suffix,
                delete=False,
            ) as temp_file:

                temp_file.write(image_bytes)

                temp_path = Path(temp_file.name)

            # The engine accepts a dictionary containing
            # a file path at the optional image step.
            engine.submit({
                "file": str(temp_path)
            })

            response = _build_session_response(engine)

            response["image_upload"] = {
                "provided": True,
                "filename": image.filename,
                "content_type": image.content_type,
            }

            return response

    except HTTPException:
        raise

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not process uploaded image: "
                f"{str(exc)}"
            ),
        ) from exc

    finally:

        if temp_path is not None:

            try:
                temp_path.unlink(missing_ok=True)

            except OSError:
                pass

        await image.close()


# ============================================================
# GET FINAL RESULT
# ============================================================

@router.get("/sessions/{session_id}/result")
def get_final_diagnostic_result(session_id: str):

    with _sessions_lock:

        engine = _get_engine(session_id)

        try:

            result = engine.get_result()

            if result is None:

                prompt = engine.next_prompt()

                return {
                    "success": True,
                    "completed": False,
                    "session_id": session_id,
                    "message": (
                        "Diagnostic session is still in progress."
                    ),
                    "prompt": prompt,
                    "result": None,
                }

            return {
                "success": True,
                "completed": True,
                "session_id": session_id,
                "result": result,
            }

        except Exception as exc:

            raise HTTPException(
                status_code=500,
                detail=(
                    "Could not retrieve final diagnosis: "
                    f"{str(exc)}"
                ),
            ) from exc


# ============================================================
# DELETE SESSION
# ============================================================

@router.delete("/sessions/{session_id}")
def delete_diagnostic_session(session_id: str):

    with _sessions_lock:

        engine = _sessions.pop(session_id, None)

        if engine is None:

            raise HTTPException(
                status_code=404,
                detail="Diagnostic session not found.",
            )

    return {
        "success": True,
        "session_id": session_id,
        "message": "Diagnostic session ended successfully.",
    }
