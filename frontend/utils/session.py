
"""
=========================================================
Aloo Sahayak 2.0
Session State Manager
=========================================================

Initializes and manages Streamlit session variables.

Supports:
- Authentication
- Application preferences
- Search and chat
- Existing diagnostic workflow
- Independent CNN analysis
- Workbook-driven Dynamic CoT
- CNN + CoT reconciliation
- Complete diagnosis report

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import streamlit as st

from utils.constants import (
    DEFAULT_LANGUAGE,
    DEFAULT_MODE,
    DEFAULT_THEME,
    PAGES,
    SESSION_KEYS,
    INTEGRATED_DIAGNOSTIC_INITIAL_STAGE,
)


# ==========================================================
# Diagnostic Defaults
# ==========================================================

def _get_diagnostic_defaults() -> dict:
    """
    Return fresh defaults for the complete diagnostic workflow.

    CNN and Dynamic CoT data are deliberately stored separately.
    """

    return {
        # Existing diagnostic state
        SESSION_KEYS["uploaded_image"]: None,
        SESSION_KEYS["crop_details"]: {},
        SESSION_KEYS["diagnostic_answers"]: {},
        SESSION_KEYS["diagnostic_result"]: None,

        # Integrated workflow navigation
        SESSION_KEYS["diagnostic_stage"]: (
            INTEGRATED_DIAGNOSTIC_INITIAL_STAGE
        ),
        SESSION_KEYS["diagnostic_workflow_status"]: "not_started",

        # Independent CNN analysis
        SESSION_KEYS["cnn_result"]: None,
        SESSION_KEYS["cnn_completed"]: False,
        SESSION_KEYS["cnn_error"]: None,

        # Dynamic CoT session
        SESSION_KEYS["cot_session_id"]: None,
        SESSION_KEYS["cot_route"]: None,
        SESSION_KEYS["cot_current_question"]: None,
        SESSION_KEYS["cot_questions"]: [],
        SESSION_KEYS["cot_answers"]: {},
        SESSION_KEYS["cot_result"]: None,
        SESSION_KEYS["cot_completed"]: False,
        SESSION_KEYS["cot_error"]: None,

        # Dynamic CoT help
        SESSION_KEYS["cot_picture_help"]: None,
        SESSION_KEYS["cot_text_help"]: None,

        # Reconciliation
        SESSION_KEYS["reconciliation_result"]: None,
        SESSION_KEYS["reconciliation_completed"]: False,
        SESSION_KEYS["reconciliation_error"]: None,

        # Complete report
        SESSION_KEYS["complete_diagnosis_report"]: None,

        # Farmer-provided observations
        SESSION_KEYS["field_observation"]: "",

        # Affected plant parts
        SESSION_KEYS["affected_plant_parts"]: [],
    }


# ==========================================================
# Session Defaults
# ==========================================================

def _get_session_defaults() -> dict:
    """
    Return fresh default values for all session variables.
    Mutable objects are recreated on every call.
    """

    defaults = {
        # Authentication
        SESSION_KEYS["logged_in"]: False,
        SESSION_KEYS["username"]: "",
        SESSION_KEYS["email"]: "",
        SESSION_KEYS["user_id"]: None,
        SESSION_KEYS["access_token"]: "",
        SESSION_KEYS["refresh_token"]: "",

        # Application preferences
        SESSION_KEYS["language"]: DEFAULT_LANGUAGE,
        SESSION_KEYS["answer_language"]: "auto",
        SESSION_KEYS["translate_answer"]: True,
        SESSION_KEYS["virtual_keyboard_enabled"]: True,
        SESSION_KEYS["keyboard_language"]: "en",
        SESSION_KEYS["theme"]: DEFAULT_THEME,
        SESSION_KEYS["mode"]: DEFAULT_MODE,

        # Chat
        SESSION_KEYS["chat_history"]: [],
        SESSION_KEYS["current_chat"]: [],
        SESSION_KEYS["history"]: [],

        # Search
        SESSION_KEYS["search_result"]: None,

        # Voice
        SESSION_KEYS["voice_enabled"]: False,

        # Navigation
        SESSION_KEYS["current_page"]: PAGES["login"],
    }

    defaults.update(_get_diagnostic_defaults())

    return defaults


# ==========================================================
# Initialize Session
# ==========================================================

def initialize_session() -> None:
    """
    Initialize missing Streamlit session variables.

    Existing values are preserved. This is important because
    Streamlit reruns the application after user interactions.
    """

    for key, default_value in _get_session_defaults().items():
        if key not in st.session_state:
            st.session_state[key] = default_value

    # Backward-compatible aliases used by earlier diagnostic forms.
    ui_language = get_language()
    st.session_state.setdefault("form_language", ui_language)
    st.session_state.setdefault("diagnosis_form_language", ui_language)


# ==========================================================
# Session Getters
# ==========================================================

def get_session_value(name: str, default=None):
    """
    Return a session value using its SESSION_KEYS name.

    Example:
        get_session_value("cnn_result")
    """

    key = SESSION_KEYS.get(name)

    if key is None:
        raise KeyError(f"Unknown session key: {name}")

    return st.session_state.get(key, default)


def set_session_value(name: str, value) -> None:
    """
    Set a session value using its SESSION_KEYS name.
    """

    key = SESSION_KEYS.get(name)

    if key is None:
        raise KeyError(f"Unknown session key: {name}")

    st.session_state[key] = value


# ==========================================================
# Application Preferences
# ==========================================================

def get_theme() -> str:
    return get_session_value("theme", DEFAULT_THEME)


def get_language() -> str:
    """Return the selected UI language."""
    return get_session_value("language", DEFAULT_LANGUAGE)


def get_answer_language() -> str:
    """Return the preferred language for AI-generated answers.

    The value may be ``auto`` (follow the UI language) or an
    explicitly selected language. It is deliberately independent
    from the UI language.
    """
    return get_session_value("answer_language", "auto")


def get_mode() -> str:
    return get_session_value("mode", DEFAULT_MODE)


def get_current_page() -> str:
    return get_session_value("current_page", PAGES["login"])


def set_language(language: str) -> None:
    """Set UI language and synchronize legacy diagnostic form keys.

    This function does not change ``answer_language``.
    """
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be a non-empty string.")

    language = language.strip()
    set_session_value("language", language)

    # Older diagnostic modules still read these aliases.
    st.session_state["form_language"] = language
    st.session_state["diagnosis_form_language"] = language


def set_answer_language(language: str) -> None:
    """Set the AI response language without changing the UI language.

    Use ``auto`` to make backend generation follow the current UI
    language. Explicit values may be display names or locale codes.
    """
    if not isinstance(language, str) or not language.strip():
        raise ValueError("answer language must be a non-empty string.")

    set_session_value("answer_language", language.strip())


def get_translate_answer() -> bool:
    return bool(get_session_value("translate_answer", True))


def set_translate_answer(enabled: bool) -> None:
    set_session_value("translate_answer", bool(enabled))


def set_mode(mode: str) -> None:
    set_session_value("mode", mode)


def toggle_theme() -> None:
    current_theme = get_theme()

    set_session_value(
        "theme",
        "Dark" if current_theme == "Light" else "Light",
    )


# ==========================================================
# User Information
# ==========================================================

def get_current_user() -> dict:
    return {
        "username": get_session_value("username", ""),
        "email": get_session_value("email", ""),
        "user_id": get_session_value("user_id"),
    }


def get_access_token() -> str:
    return get_session_value("access_token", "")


def is_logged_in() -> bool:
    return bool(get_session_value("logged_in", False))


# ==========================================================
# Authentication
# ==========================================================

def login_user(user_info: dict) -> None:
    """
    Save user information after successful authentication.
    """

    if not isinstance(user_info, dict):
        raise TypeError("user_info must be a dictionary.")

    initialize_session()

    set_session_value("logged_in", True)
    set_session_value(
        "username",
        user_info.get("username", ""),
    )
    set_session_value(
        "email",
        user_info.get("email", ""),
    )
    set_session_value(
        "user_id",
        user_info.get("user_id"),
    )
    set_session_value(
        "access_token",
        user_info.get("access_token", ""),
    )
    set_session_value(
        "refresh_token",
        user_info.get("refresh_token", ""),
    )
    set_session_value(
        "current_page",
        PAGES["home"],
    )


def logout_user() -> None:
    """
    Clear the session and restore all default values.
    """

    st.session_state.clear()
    initialize_session()


# ==========================================================
# Navigation
# ==========================================================

def navigate(page: str) -> None:
    set_session_value("current_page", page)


# ==========================================================
# Voice
# ==========================================================

def is_voice_enabled() -> bool:
    return bool(get_session_value("voice_enabled", False))


def enable_voice(enable: bool) -> None:
    set_session_value("voice_enabled", bool(enable))


# ==========================================================
# Uploaded Image
# ==========================================================

def get_uploaded_image():
    return get_session_value("uploaded_image")


def set_uploaded_image(image) -> None:
    set_session_value("uploaded_image", image)


# ==========================================================
# Crop Details
# ==========================================================

def get_crop_details() -> dict:
    value = get_session_value("crop_details", {})
    return value if isinstance(value, dict) else {}


def set_crop_details(details: dict) -> None:
    if not isinstance(details, dict):
        raise TypeError("Crop details must be a dictionary.")

    set_session_value("crop_details", details)


# ==========================================================
# Existing Diagnostic Answers
# ==========================================================

def get_diagnostic_answers() -> dict:
    value = get_session_value("diagnostic_answers", {})
    return value if isinstance(value, dict) else {}


def save_answer(question, answer) -> None:
    """
    Save one answer in the legacy diagnostic answer dictionary.

    Dynamic CoT answers must use save_cot_answer() instead.
    """

    answers = get_diagnostic_answers().copy()
    answers[question] = answer

    set_session_value("diagnostic_answers", answers)


# ==========================================================
# Independent CNN Analysis
# ==========================================================

def get_cnn_result():
    return get_session_value("cnn_result")


def set_cnn_result(result) -> None:
    if result is not None and not isinstance(result, dict):
        raise TypeError("CNN result must be a dictionary or None.")

    set_session_value("cnn_result", result)
    set_session_value("cnn_completed", result is not None)
    set_session_value("cnn_error", None)


def set_cnn_error(error) -> None:
    set_session_value("cnn_error", str(error))
    set_session_value("cnn_completed", False)


def is_cnn_completed() -> bool:
    return bool(get_session_value("cnn_completed", False))


# ==========================================================
# Dynamic CoT Session
# ==========================================================

def get_cot_session_id():
    return get_session_value("cot_session_id")


def set_cot_session_id(session_id) -> None:
    set_session_value("cot_session_id", session_id)


def get_cot_route():
    return get_session_value("cot_route")


def set_cot_route(route) -> None:
    set_session_value("cot_route", route)


def get_cot_questions() -> list:
    value = get_session_value("cot_questions", [])
    return value if isinstance(value, list) else []


def set_cot_questions(questions: list) -> None:
    if not isinstance(questions, list):
        raise TypeError("CoT questions must be a list.")

    set_session_value("cot_questions", questions)


def get_cot_answers() -> dict:
    value = get_session_value("cot_answers", {})
    return value if isinstance(value, dict) else {}


def save_cot_answer(question_id, answer) -> None:
    """
    Save an answer belonging to the independent Dynamic CoT flow.

    This does not modify CNN output or legacy diagnostic answers.
    """

    if question_id is None:
        raise ValueError("A CoT question identifier is required.")

    answers = get_cot_answers().copy()
    answers[str(question_id)] = answer

    set_session_value("cot_answers", answers)


def get_cot_result():
    return get_session_value("cot_result")


def set_cot_result(result) -> None:
    if result is not None and not isinstance(result, dict):
        raise TypeError("CoT result must be a dictionary or None.")

    set_session_value("cot_result", result)
    set_session_value("cot_completed", result is not None)
    set_session_value("cot_error", None)


def is_cot_completed() -> bool:
    return bool(get_session_value("cot_completed", False))


def set_cot_error(error) -> None:
    set_session_value("cot_error", str(error))
    set_session_value("cot_completed", False)


# ==========================================================
# Dynamic CoT Help
# ==========================================================

def set_cot_picture_help(help_data) -> None:
    set_session_value("cot_picture_help", help_data)


def get_cot_picture_help():
    return get_session_value("cot_picture_help")


def set_cot_text_help(help_data) -> None:
    set_session_value("cot_text_help", help_data)


def get_cot_text_help():
    return get_session_value("cot_text_help")


# ==========================================================
# Field Observation and Affected Plant Parts
# ==========================================================

def set_field_observation(observation: str) -> None:
    set_session_value(
        "field_observation",
        str(observation or ""),
    )


def get_field_observation() -> str:
    return get_session_value("field_observation", "")


def set_affected_plant_parts(parts: list) -> None:
    if not isinstance(parts, list):
        raise TypeError("Affected plant parts must be a list.")

    set_session_value("affected_plant_parts", parts)


def get_affected_plant_parts() -> list:
    value = get_session_value("affected_plant_parts", [])
    return value if isinstance(value, list) else []


# ==========================================================
# Reconciliation
# ==========================================================

def get_reconciliation_result():
    return get_session_value("reconciliation_result")


def set_reconciliation_result(result) -> None:
    if result is not None and not isinstance(result, dict):
        raise TypeError(
            "Reconciliation result must be a dictionary or None."
        )

    set_session_value("reconciliation_result", result)
    set_session_value(
        "reconciliation_completed",
        result is not None,
    )
    set_session_value("reconciliation_error", None)


def is_reconciliation_completed() -> bool:
    return bool(
        get_session_value("reconciliation_completed", False)
    )


def set_reconciliation_error(error) -> None:
    set_session_value("reconciliation_error", str(error))
    set_session_value("reconciliation_completed", False)


# ==========================================================
# Complete Diagnosis Report
# ==========================================================

def get_complete_diagnosis_report():
    return get_session_value("complete_diagnosis_report")


def set_complete_diagnosis_report(report) -> None:
    if report is not None and not isinstance(report, dict):
        raise TypeError(
            "Complete diagnosis report must be a dictionary or None."
        )

    set_session_value("complete_diagnosis_report", report)


# ==========================================================
# Diagnostic Workflow Navigation
# ==========================================================

def get_diagnostic_stage() -> int:
    try:
        return int(get_session_value("diagnostic_stage", 0))
    except (TypeError, ValueError):
        return 0


def set_diagnostic_stage(stage: int) -> None:
    if not isinstance(stage, int) or stage < 0:
        raise ValueError(
            "Diagnostic stage must be a non-negative integer."
        )

    set_session_value("diagnostic_stage", stage)


def get_diagnostic_workflow_status() -> str:
    return get_session_value(
        "diagnostic_workflow_status",
        "not_started",
    )


def set_diagnostic_workflow_status(status: str) -> None:
    allowed_statuses = {
        "not_started",
        "in_progress",
        "cnn_completed",
        "cot_in_progress",
        "cot_completed",
        "reconciliation_completed",
        "completed",
        "error",
    }

    if status not in allowed_statuses:
        raise ValueError(
            f"Invalid diagnostic workflow status: {status}"
        )

    set_session_value("diagnostic_workflow_status", status)


# ==========================================================
# Current Chat
# ==========================================================

def get_current_chat() -> list:
    value = get_session_value("current_chat", [])
    return value if isinstance(value, list) else []


# ==========================================================
# Reset Helpers
# ==========================================================

def reset_diagnostic() -> None:
    """
    Clear all data belonging to the diagnostic workflow.

    This resets:
    - Uploaded image
    - Crop information
    - Legacy diagnostic answers
    - CNN analysis
    - Dynamic CoT session and answers
    - Reconciliation
    - Complete report

    Authentication, language, theme, Search Mode and chat
    history are preserved.
    """

    for key, default_value in _get_diagnostic_defaults().items():
        st.session_state[key] = default_value


def reset_search() -> None:
    """
    Clear Search Mode data without modifying diagnostic results.
    """

    st.session_state[SESSION_KEYS["uploaded_image"]] = None
    st.session_state[SESSION_KEYS["search_result"]] = None
    st.session_state[SESSION_KEYS["current_chat"]] = []


def new_chat() -> None:
    """
    Start a new chat and remove its uploaded image.

    Diagnostic state is not reset by this function.
    """

    st.session_state[SESSION_KEYS["current_chat"]] = []
    st.session_state[SESSION_KEYS["uploaded_image"]] = None
