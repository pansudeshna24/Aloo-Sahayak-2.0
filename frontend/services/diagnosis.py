
"""
=========================================================
Aloo Sahayak 2.0
Disease Diagnosis Service
=========================================================

Responsibilities:
- Existing multi-turn diagnosis workflow
- Existing sequential eight-answer submission
- Optional image analysis
- Independent CNN image analysis
- Workbook-driven Dynamic CoT sessions
- Dynamic CoT answer submission
- Optional Dynamic CoT image upload
- Dynamic CoT result retrieval
- Dynamic CoT session deletion

IMPORTANT:
- CNN and Dynamic CoT are independent workflows.
- CNN predictions are never passed into CoT route selection.
- CNN predictions are never passed into CoT question generation.
- Independent CNN analysis uses trigger_rag=False.
- Dynamic CoT questions are controlled by the backend workbook.
- Reconciliation is handled separately.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from __future__ import annotations

import re

from typing import Any, Dict, List, Optional, Union
from urllib.parse import quote

from services.api import (
    APIError,
    api_get,
    api_post,
    api_delete,
    get_response_data,
)

from utils.constants import (
    API_TIMEOUT,
    DYNAMIC_COT_ENDPOINTS,
    IMAGE_ENDPOINTS,
    MAX_IMAGE_SIZE_BYTES,
)


# =========================================================
# EXISTING EIGHT DIAGNOSIS FACTORS
# =========================================================

DIAGNOSIS_FACTORS = [
    "general_appearance",
    "wilting",
    "growth_habit",
    "stems",
    "leaves",
    "tubers",
    "roots",
    "period",
]


# =========================================================
# VALIDATE CHAT ID
# =========================================================

def _validate_chat_id(chat_id: str) -> str:
    """
    Validate and normalize a diagnosis chat ID.
    """

    if chat_id is None:
        raise ValueError(
            "A valid diagnosis chat ID is required."
        )

    clean_chat_id = str(chat_id).strip()

    if not clean_chat_id:
        raise ValueError(
            "A valid diagnosis chat ID is required."
        )

    return clean_chat_id


# =========================================================
# VALIDATE DYNAMIC COT SESSION ID
# =========================================================

def _validate_cot_session_id(session_id: str) -> str:
    """
    Validate and normalize a Dynamic CoT session ID.
    """

    if session_id is None:
        raise ValueError(
            "A valid Dynamic CoT session ID is required."
        )

    clean_id = str(session_id).strip()

    if not clean_id:
        raise ValueError(
            "A valid Dynamic CoT session ID is required."
        )

    return clean_id


# =========================================================
# SAFE PATH PARAMETER
# =========================================================

def _safe_path_id(value: str) -> str:
    """
    URL-encode an ID before inserting it into an API path.

    This prevents special characters in an ID from
    changing the structure of the endpoint path.
    """

    return quote(
        str(value),
        safe="",
    )


# =========================================================
# NORMALIZE LANGUAGE
# =========================================================

def _normalize_language(
    language: Optional[str],
) -> str:
    """Normalize the legacy API language value without changing its contract."""
    return language.strip() if isinstance(language, str) and language.strip() else "English"


# =========================================================
# VALIDATE API RESPONSE
# =========================================================

def _read_dict_response(
    response: Any,
    error_message: str,
) -> Dict[str, Any]:
    """
    Extract and validate a dictionary API response.

    The API service remains responsible for:
    - HTTP status handling
    - Authentication
    - Token handling
    - Network errors
    """

    data = get_response_data(response)

    if not isinstance(data, dict):
        raise APIError(error_message)

    return data


# =========================================================
# NORMALIZE IMAGE ANALYSIS RESPONSE
# =========================================================

def _normalize_image_analysis_response(
    response_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Normalize the image-analysis response without discarding backend fields.

    The current backend returns backward-compatible top-level fields and
    explicit independent model fields: CNN, CLIP, RAG and source documents.
    A shallow copy preserves additional fields returned by future backend
    versions while ensuring predictable types for the frontend.
    """

    if not isinstance(response_data, dict):
        raise APIError(
            "The image analysis service returned an invalid response."
        )

    data = dict(response_data)

    # -----------------------------------------------------
    # CNN RESULT
    # -----------------------------------------------------

    cnn_result = data.get("cnn")
    if not isinstance(cnn_result, dict):
        cnn_result = None

    # Support a backend response containing explicit CNN fields without
    # the nested "cnn" object. Do not mistake the legacy top-level
    # prediction for CNN: it can be a CLIP fallback.
    if cnn_result is None and any(
        key in data
        for key in (
            "cnn_prediction",
            "cnn_confidence",
            "cnn_top_predictions",
            "cnn_model_name",
            "cnn_model_version",
        )
    ):
        cnn_result = {
            "prediction": data.get("cnn_prediction"),
            "confidence": data.get("cnn_confidence"),
            "confidence_type": data.get("cnn_confidence_type"),
            "top_predictions": data.get("cnn_top_predictions", []),
            "model_name": data.get("cnn_model_name"),
            "model_version": data.get("cnn_model_version"),
        }

    if cnn_result is not None:
        data["cnn"] = cnn_result
        data.setdefault("cnn_prediction", cnn_result.get("prediction"))
        data.setdefault("cnn_confidence", cnn_result.get("confidence"))
        data.setdefault(
            "cnn_confidence_type", cnn_result.get("confidence_type")
        )
        data.setdefault(
            "cnn_top_predictions", cnn_result.get("top_predictions", [])
        )
        data.setdefault("cnn_model_name", cnn_result.get("model_name"))
        data.setdefault("cnn_model_version", cnn_result.get("model_version"))
    else:
        data.setdefault("cnn", None)
        data.setdefault("cnn_prediction", None)
        data.setdefault("cnn_confidence", None)
        data.setdefault("cnn_confidence_type", None)
        data.setdefault("cnn_top_predictions", [])
        data.setdefault("cnn_model_name", None)
        data.setdefault("cnn_model_version", None)

    # -----------------------------------------------------
    # CLIP RESULT
    # -----------------------------------------------------

    clip_result = data.get("clip")
    if not isinstance(clip_result, dict):
        clip_result = None

    data.setdefault(
        "clip_prediction",
        (
            (clip_result.get("display_name") or clip_result.get("prediction"))
            if clip_result else None
        ),
    )
    data.setdefault(
        "clip_confidence",
        clip_result.get("confidence") if clip_result else None,
    )

    # -----------------------------------------------------
    # OPTIONAL RAG RESULT
    # -----------------------------------------------------

    data.setdefault("rag_response", None)
    data.setdefault("rag_query", None)
    data.setdefault(
        "rag_status",
        "success" if data.get("rag_response") else "not_requested",
    )

    source_documents = data.get("source_documents")
    if not isinstance(source_documents, list):
        source_documents = []
    data["source_documents"] = source_documents

    # -----------------------------------------------------
    # BACKWARD-COMPATIBLE IMAGE FIELDS
    # -----------------------------------------------------

    data.setdefault("prediction", "Unknown Disease")
    data.setdefault("confidence", None)

    top_candidates = data.get("top_candidates")
    if not isinstance(top_candidates, list):
        top_candidates = data.get("cnn_top_predictions", [])
    if not isinstance(top_candidates, list):
        top_candidates = []
    data["top_candidates"] = top_candidates

    matched_images = data.get("matched_ref_images")
    if not isinstance(matched_images, list):
        matched_images = []
    data["matched_ref_images"] = matched_images

    visual_evidence = data.get("visual_evidence")
    if not isinstance(visual_evidence, dict):
        visual_evidence = {}
    data["visual_evidence"] = visual_evidence

    data.setdefault("segmentation", None)
    data.setdefault("severity", None)

    visualizations = data.get("visualizations")
    if not isinstance(visualizations, dict):
        visualizations = {}
    data["visualizations"] = visualizations

    # This flag describes CNN availability only; it is not inferred from
    # the legacy prediction field or from CLIP output.
    data["cnn_available"] = bool(
        isinstance(data.get("cnn"), dict)
        and data["cnn"].get("prediction")
    )

    return data


# =========================================================
# PREPARE IMAGE FOR MULTIPART UPLOAD
# =========================================================

def _prepare_image_file(image):
    """
    Prepare an image for multipart API upload.

    Supported inputs:
        1. Streamlit UploadedFile
        2. File-like object
        3. Raw bytes
        4. bytearray

    Returns:
        {
            "image": (
                filename,
                image_bytes,
                mime_type
            )
        }

    Returns None when no valid image is supplied.

    This function does not modify the original image.
    """

    if image is None:
        return None

    # -----------------------------------------------------
    # DEFAULT METADATA
    # -----------------------------------------------------

    filename = getattr(
        image,
        "name",
        "crop_image.jpg",
    )

    mime_type = getattr(
        image,
        "type",
        None,
    )

    if not isinstance(filename, str) or not filename.strip():
        filename = "crop_image.jpg"

    filename = filename.strip()

    if not isinstance(mime_type, str) or not mime_type.strip():
        mime_type = "image/jpeg"

    mime_type = mime_type.strip()

    # -----------------------------------------------------
    # EXTRACT IMAGE BYTES
    # -----------------------------------------------------

    image_bytes = None

    # Streamlit UploadedFile.
    if hasattr(image, "getvalue"):

        try:
            image_bytes = image.getvalue()

        except Exception as error:
            raise ValueError(
                f"Could not read the uploaded image: {error}"
            ) from error

    # File-like object.
    elif hasattr(image, "read"):

        try:
            image_bytes = image.read()

        except Exception as error:
            raise ValueError(
                f"Could not read the image file: {error}"
            ) from error

    # Raw bytes.
    elif isinstance(image, (bytes, bytearray, memoryview)):

        image_bytes = bytes(image)

    else:
        raise ValueError(
            "Unsupported image input. "
            "Please provide an uploaded image or image bytes."
        )

    # -----------------------------------------------------
    # VALIDATE IMAGE CONTENT
    # -----------------------------------------------------

    if image_bytes is None or len(image_bytes) == 0:
        raise ValueError(
            "The uploaded image is empty."
        )

    if not isinstance(image_bytes, bytes):
        image_bytes = bytes(image_bytes)

    # -----------------------------------------------------
    # VALIDATE IMAGE SIZE
    # -----------------------------------------------------

    if (
        MAX_IMAGE_SIZE_BYTES
        and len(image_bytes) > MAX_IMAGE_SIZE_BYTES
    ):
        maximum_mb = (
            MAX_IMAGE_SIZE_BYTES / (1024 * 1024)
        )

        raise ValueError(
            f"Image size exceeds the maximum allowed "
            f"limit of {maximum_mb:.1f} MB."
        )

    # -----------------------------------------------------
    # RETURN MULTIPART STRUCTURE
    # -----------------------------------------------------

    return {
        "image": (
            filename,
            image_bytes,
            mime_type,
        )
    }


# =========================================================
# CREATE DIAGNOSIS CHAT
# =========================================================

def create_diagnosis_chat(
    name: str = "Disease Diagnosis Session",
) -> str:
    """
    Create a new diagnosis chat session.

    Endpoint:
        POST /api/chats

    Returns:
        chat_id as a string.
    """

    clean_name = (
        str(name).strip()
        if name is not None
        else ""
    )

    if not clean_name:
        clean_name = "Disease Diagnosis Session"

    response = api_post(
        "/api/chats",
        json_data={
            "name": clean_name,
        },
        authenticated=True,
    )

    data = _read_dict_response(
        response,
        "Could not create a disease diagnosis session.",
    )

    chat_id = data.get("id")

    if chat_id is None or not str(chat_id).strip():
        raise APIError(
            "The backend did not return a valid diagnosis chat ID."
        )

    return str(chat_id)


# =========================================================
# START EXISTING GUIDED DIAGNOSIS
# =========================================================

def start_diagnosis(
    chat_id: str,
    initial_observation: Optional[str] = None,
    visible_symptoms: Optional[str] = None,
    image_details: Optional[str] = None,
    use_llm: bool = True,
    language: str = "English",
) -> Dict[str, Any]:
    """
    Start or resume the existing guided diagnosis.

    Endpoint:
        POST /api/chats/{chat_id}/diagnosis/start

    Optional inputs:
        - initial_observation
        - visible_symptoms
        - image_details

    The backend controls diagnosis state.
    """

    chat_id = _validate_chat_id(chat_id)
    safe_chat_id = _safe_path_id(chat_id)

    clean_observation = (
        initial_observation.strip()
        if (
            isinstance(initial_observation, str)
            and initial_observation.strip()
        )
        else None
    )

    clean_symptoms = (
        visible_symptoms.strip()
        if (
            isinstance(visible_symptoms, str)
            and visible_symptoms.strip()
        )
        else None
    )

    clean_image_details = (
        image_details.strip()
        if (
            isinstance(image_details, str)
            and image_details.strip()
        )
        else None
    )

    clean_language = _normalize_language(language)

    payload = {
        "initial_observation": clean_observation,
        "visible_symptoms": clean_symptoms,
        "image_details": clean_image_details,
        "use_llm": bool(use_llm),
        "language": clean_language,
    }

    response = api_post(
        f"/api/chats/{safe_chat_id}/diagnosis/start",
        json_data=payload,
        authenticated=True,
    )

    return _read_dict_response(
        response,
        "The diagnosis service returned an invalid response "
        "when starting the diagnosis.",
    )


# =========================================================
# SUBMIT ONE EXISTING DIAGNOSIS ANSWER
# =========================================================

def submit_diagnosis_answer(
    chat_id: str,
    answer: str,
    use_llm: bool = True,
    language: str = "English",
) -> Dict[str, Any]:
    """
    Submit one answer to the existing diagnosis engine.

    Endpoint:
        POST /api/chats/{chat_id}/diagnosis/answer
    """

    chat_id = _validate_chat_id(chat_id)
    safe_chat_id = _safe_path_id(chat_id)

    if answer is None:
        raise ValueError("An answer is required.")

    if not isinstance(answer, str):
        answer = str(answer)

    clean_answer = answer.strip()

    if not clean_answer:
        raise ValueError("An answer is required.")

    clean_language = _normalize_language(language)

    response = api_post(
        f"/api/chats/{safe_chat_id}/diagnosis/answer",
        json_data={
            "answer": clean_answer,
            "use_llm": bool(use_llm),
            "language": clean_language,
        },
        authenticated=True,
    )

    return _read_dict_response(
        response,
        "The diagnosis service returned an invalid response "
        "after submitting an answer.",
    )


# =========================================================
# NORMALIZE EXISTING DIAGNOSIS ANSWERS
# =========================================================

def _normalize_diagnosis_answers(
    answers: Union[
        Dict[str, Any],
        List[Any],
    ],
) -> List[Dict[str, str]]:
    """
    Normalize existing diagnosis answers.

    Supported dictionary format:

        {
            "general_appearance": "Normal",
            "wilting": "No"
        }

    Supported list format:

        [
            {
                "factor": "general_appearance",
                "answer": "Normal"
            }
        ]

    Also supports:
        - List of dictionaries containing answer only.
        - List of answer strings.
    """

    normalized: List[Dict[str, str]] = []

    # -----------------------------------------------------
    # FORMAT 1: DICTIONARY
    # -----------------------------------------------------

    if isinstance(answers, dict):

        for factor in DIAGNOSIS_FACTORS:

            value = answers.get(factor, "")

            if value is None:
                value = ""

            normalized.append({
                "factor": factor,
                "answer": str(value).strip(),
            })

        return normalized

    # -----------------------------------------------------
    # VALIDATE LIST
    # -----------------------------------------------------

    if not isinstance(answers, list):
        raise ValueError(
            "Diagnosis answers must be provided as "
            "either a dictionary or a list."
        )

    if not answers:
        raise ValueError(
            "No diagnosis answers were provided."
        )

    # -----------------------------------------------------
    # FORMAT 2 / 3: LIST OF DICTIONARIES
    # -----------------------------------------------------

    if all(isinstance(item, dict) for item in answers):

        has_factor = any(
            item.get("factor")
            for item in answers
        )

        # Explicit factor names.
        if has_factor:

            answer_map: Dict[str, Any] = {}

            for index, item in enumerate(
                answers,
                start=1,
            ):

                factor = str(
                    item.get("factor", "")
                ).strip()

                answer = item.get("answer", "")

                if not factor:
                    continue

                if factor not in DIAGNOSIS_FACTORS:
                    raise ValueError(
                        f"Unknown diagnosis factor '{factor}' "
                        f"at answer {index}."
                    )

                answer_map[factor] = answer

            for factor in DIAGNOSIS_FACTORS:

                value = answer_map.get(factor, "")

                if value is None:
                    value = ""

                normalized.append({
                    "factor": factor,
                    "answer": str(value).strip(),
                })

            return normalized

        # Positional list of dictionaries.
        for index, factor in enumerate(DIAGNOSIS_FACTORS):

            value = ""

            if index < len(answers):
                value = answers[index].get("answer", "")

            if value is None:
                value = ""

            normalized.append({
                "factor": factor,
                "answer": str(value).strip(),
            })

        return normalized

    # -----------------------------------------------------
    # FORMAT 4: LIST OF STRINGS / VALUES
    # -----------------------------------------------------

    for index, factor in enumerate(DIAGNOSIS_FACTORS):

        value = ""

        if index < len(answers):
            value = answers[index]

        if value is None:
            value = ""

        normalized.append({
            "factor": factor,
            "answer": str(value).strip(),
        })

    return normalized


# =========================================================
# VALIDATE EXISTING DIAGNOSIS ANSWERS
# =========================================================

def _validate_diagnosis_answers(
    answers: List[Dict[str, str]],
) -> None:
    """
    Validate the legacy eight-answer workflow.

    Requirements:
        - Exactly eight answers.
        - Expected factor order.
        - No empty answers.
    """

    if len(answers) != len(DIAGNOSIS_FACTORS):
        raise ValueError(
            "Exactly 8 diagnosis answers are required."
        )

    for index, expected_factor in enumerate(
        DIAGNOSIS_FACTORS
    ):

        item = answers[index]

        if not isinstance(item, dict):
            raise ValueError(
                f"Invalid diagnosis answer at question {index + 1}."
            )

        actual_factor = str(
            item.get("factor", "")
        ).strip()

        if actual_factor != expected_factor:
            raise ValueError(
                f"Diagnosis answer order is invalid at question "
                f"{index + 1}. Expected '{expected_factor}', "
                f"received '{actual_factor}'."
            )

        answer = item.get("answer", "")

        if answer is None:
            answer = ""

        answer = str(answer).strip()

        if not answer:
            raise ValueError(
                f"Please answer '{expected_factor}' "
                "before continuing."
            )

        item["answer"] = answer


# =========================================================
# SUBMIT ALL EIGHT EXISTING DIAGNOSIS ANSWERS
# =========================================================

def submit_diagnosis_answers(
    chat_id: str,
    answers: Union[
        Dict[str, Any],
        List[Any],
    ],
    use_llm: bool = True,
    language: str = "English",
) -> Dict[str, Any]:
    """
    Submit all eight existing diagnosis answers sequentially.

    The backend accepts one answer per request.

    This function:
        1. Normalizes answers.
        2. Validates all eight answers.
        3. Submits answers sequentially.
        4. Returns the final backend response.

    This is the legacy eight-question workflow.
    It is not the workbook-driven Dynamic CoT workflow.
    """

    chat_id = _validate_chat_id(chat_id)
    clean_language = _normalize_language(language)

    normalized_answers = _normalize_diagnosis_answers(
        answers
    )

    _validate_diagnosis_answers(
        normalized_answers
    )

    last_response: Dict[str, Any] = {}

    for index, item in enumerate(
        normalized_answers,
        start=1,
    ):

        factor = item["factor"]
        answer = item["answer"]

        try:

            last_response = submit_diagnosis_answer(
                chat_id=chat_id,
                answer=answer,
                use_llm=use_llm,
                language=clean_language,
            )

        except Exception as error:

            raise APIError(
                "Diagnosis submission failed at "
                f"question {index} ({factor}): {error}"
            ) from error

    return last_response


# =========================================================
# GET PERSISTED EXISTING DIAGNOSIS STATE
# =========================================================

def get_diagnosis_state(
    chat_id: str,
) -> Optional[Dict[str, Any]]:
    """
    Fetch persisted legacy diagnosis state.

    Endpoint:
        GET /api/chats/{chat_id}/diagnosis/state

    Returns:
        Dictionary when available.
        None when the API returns a non-dictionary response.

    API errors are allowed to propagate so the caller can
    distinguish network/authentication errors from no data.
    """

    chat_id = _validate_chat_id(chat_id)
    safe_chat_id = _safe_path_id(chat_id)

    response = api_get(
        f"/api/chats/{safe_chat_id}/diagnosis/state",
        authenticated=True,
    )

    data = get_response_data(response)

    if isinstance(data, dict):
        return data

    return None


# =========================================================
# EXISTING IMAGE ANALYSIS
# =========================================================

def analyze_crop_image(
    chat_id: str,
    image,
    language: str = "English",
    trigger_rag: bool = False,
) -> Dict[str, Any]:
    """
    Run image-based disease classification.

    Endpoint:
        POST /api/analyze-image

    Parameters:
        chat_id:
            Active chat session ID.

        image:
            Streamlit UploadedFile, file-like object or bytes.

        language:
            Requested response language.

        trigger_rag:
            Whether the backend should trigger downstream RAG.

    For independent CNN analysis, use trigger_rag=False.
    """

    chat_id = _validate_chat_id(chat_id)

    files = _prepare_image_file(image)

    if files is None:
        raise ValueError(
            "No valid image was provided."
        )

    clean_language = _normalize_language(language)

    response = api_post(
        IMAGE_ENDPOINTS["analyze"],
        data={
            "chat_id": chat_id,
            "language": clean_language,
            "trigger_rag": str(bool(trigger_rag)).lower(),
        },
        files=files,
        authenticated=True,
    )

    response_data = _read_dict_response(
        response,
        "The image analysis service returned an invalid response.",
    )

    return _normalize_image_analysis_response(response_data)


# =========================================================
# INDEPENDENT CNN ANALYSIS
# =========================================================

def analyze_cnn_image(
    chat_id: str,
    image,
    language: str = "English",
) -> Dict[str, Any]:
    """
    Run CNN image analysis independently of Dynamic CoT.

    This calls the existing image endpoint with:

        trigger_rag=False

    CNN output is not passed into:
        - CoT route selection
        - CoT question generation
        - CoT answer submission

    The returned dictionary is the backend's CNN response.
    """

    result = analyze_crop_image(
        chat_id=chat_id,
        image=image,
        language=language,
        trigger_rag=False,
    )

    # Keep the complete normalized response. Never map the legacy top-level
    # "prediction" to CNN because that field may be a CLIP fallback.
    result.setdefault("cnn_available", bool(result.get("cnn_prediction")))

    return result


# =========================================================
# DYNAMIC COT — BUILD SESSION ENDPOINT
# =========================================================

def _cot_session_endpoint(
    endpoint_key: str,
    session_id: str,
) -> str:
    """
    Build a Dynamic CoT session endpoint from constants.py.

    The endpoint templates are configured in:
        utils.constants.DYNAMIC_COT_ENDPOINTS
    """

    session_id = _validate_cot_session_id(session_id)
    safe_session_id = _safe_path_id(session_id)

    template = DYNAMIC_COT_ENDPOINTS.get(endpoint_key)

    if not isinstance(template, str) or not template.strip():
        raise APIError(
            f"Dynamic CoT endpoint '{endpoint_key}' "
            "is not configured."
        )

    if "{session_id}" not in template:
        raise APIError(
            f"Dynamic CoT endpoint '{endpoint_key}' "
            "does not contain the session ID placeholder."
        )

    return template.format(
        session_id=safe_session_id
    )


# =========================================================
# DYNAMIC COT — READ RESPONSE
# =========================================================

def _read_cot_response(
    response: Any,
) -> Dict[str, Any]:
    """
    Parse and validate a Dynamic CoT API response.

    Expected response:
        {
            "session_id": "...",
            "prompt": {...},
            "completed": false
        }

    The backend may return additional fields.
    They are preserved without modification.
    """

    return _read_dict_response(
        response,
        "The Dynamic CoT service returned an invalid response.",
    )


# =========================================================
# DYNAMIC COT — START SESSION
# =========================================================

def start_dynamic_cot_session() -> Dict[str, Any]:
    """
    Start a new workbook-driven Dynamic CoT session.

    Endpoint:
        POST /diagnosis/sessions

    The backend loads the current workbook-driven
    diagnostic sequence and returns the first prompt.

    Returns:
        Backend response dictionary.
    """

    endpoint = DYNAMIC_COT_ENDPOINTS.get("start")

    if not isinstance(endpoint, str) or not endpoint.strip():
        raise APIError(
            "Dynamic CoT start endpoint is not configured."
        )

    response = api_post(
        endpoint,
        authenticated=True,
    )

    data = _read_cot_response(response)

    session_id = data.get("session_id")

    if session_id is None or not str(session_id).strip():
        raise APIError(
            "The backend did not return a valid "
            "Dynamic CoT session ID."
        )

    # Keep the original backend session ID.
    data["session_id"] = str(session_id).strip()

    return data


# =========================================================
# DYNAMIC COT — GET SESSION
# =========================================================

def get_dynamic_cot_session(
    session_id: str,
) -> Dict[str, Any]:
    """
    Retrieve the current Dynamic CoT session.

    Endpoint:
        GET /diagnosis/sessions/{session_id}

    Returns:
        Current session, prompt and completion status.
    """

    endpoint = _cot_session_endpoint(
        "session",
        session_id,
    )

    response = api_get(
        endpoint,
        authenticated=True,
    )

    return _read_cot_response(response)


# =========================================================
# DYNAMIC COT — SUBMIT ANSWER
# =========================================================

def submit_dynamic_cot_answer(
    session_id: str,
    answer: Any,
) -> Dict[str, Any]:
    """
    Submit one answer to the current Dynamic CoT question.

    Endpoint:
        POST /diagnosis/sessions/{session_id}/answers

    Supported answer types:
        - String
        - List of selected plant parts
        - Other JSON-compatible answer values supported
          by the backend.

    The optional image step may use:
        "skip"

    The backend decides the next question.
    """

    endpoint = _cot_session_endpoint(
        "answer",
        session_id,
    )

    if answer is None:
        raise ValueError(
            "An answer is required."
        )

    if isinstance(answer, str):
        clean_answer = answer.strip()
        if not clean_answer:
            raise ValueError("An answer is required.")
        # "skip" is a valid answer for the optional Dynamic CoT image step.
        answer = "skip" if clean_answer.casefold() == "skip" else clean_answer

    elif isinstance(answer, list):

        if not answer:
            raise ValueError(
                "Please select at least one option."
            )

        answer = [
            str(item).strip()
            for item in answer
            if item is not None and str(item).strip()
        ]

        if not answer:
            raise ValueError(
                "Please select at least one valid option."
            )

    elif isinstance(answer, dict):

        if not answer:
            raise ValueError(
                "An answer is required."
            )

    elif isinstance(answer, (int, float, bool)):

        # Preserve JSON-compatible scalar answers.
        pass

    else:
        raise ValueError(
            "Unsupported Dynamic CoT answer type."
        )

    response = api_post(
        endpoint,
        json_data={
            "answer": answer,
        },
        authenticated=True,
    )

    return _read_cot_response(response)


# =========================================================
# DYNAMIC COT — OPTIONAL IMAGE UPLOAD
# =========================================================

def upload_dynamic_cot_image(
    session_id: str,
    image,
) -> Dict[str, Any]:
    """
    Upload an optional farmer image to a Dynamic CoT session.

    Endpoint:
        POST /diagnosis/sessions/{session_id}/image

    IMPORTANT:
        This endpoint uploads supporting image evidence.
        It does not call independent CNN inference.

    CNN image analysis must continue to use:
        analyze_cnn_image()

    Returns:
        Updated Dynamic CoT response.
    """

    endpoint = _cot_session_endpoint(
        "image",
        session_id,
    )

    files = _prepare_image_file(image)

    if files is None:
        raise ValueError(
            "Please select a valid image."
        )

    response = api_post(
        endpoint,
        files=files,
        authenticated=True,
    )

    return _read_cot_response(response)


# =========================================================
# DYNAMIC COT — GET FINAL RESULT
# =========================================================

def get_dynamic_cot_result(
    session_id: str,
) -> Dict[str, Any]:
    """
    Retrieve the final Dynamic CoT result.

    Endpoint:
        GET /diagnosis/sessions/{session_id}/result

    This function retrieves the backend's final result.
    It does not independently invent or modify a diagnosis.
    """

    endpoint = _cot_session_endpoint(
        "result",
        session_id,
    )

    response = api_get(
        endpoint,
        authenticated=True,
    )

    return _read_cot_response(response)


# =========================================================
# DYNAMIC COT — DELETE SESSION
# =========================================================

def delete_dynamic_cot_session(
    session_id: str,
) -> Optional[Dict[str, Any]]:
    """
    Delete a Dynamic CoT session.

    Endpoint:
        DELETE /diagnosis/sessions/{session_id}

    Returns:
        Dictionary response when supplied by the backend.
        None when the backend returns no response body.
    """

    endpoint = _cot_session_endpoint(
        "delete",
        session_id,
    )

    response = api_delete(
        endpoint,
        authenticated=True,
    )

    if response is None:
        return None

    data = get_response_data(response)

    if isinstance(data, dict):
        return data

    return None
