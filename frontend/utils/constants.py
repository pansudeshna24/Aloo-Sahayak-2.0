
"""
=========================================================
Aloo Sahayak 2.0
Frontend Global Constants
=========================================================

Central configuration for:
- Application metadata and assets
- Backend API endpoints
- Authentication
- Search / RAG
- Legacy and Dynamic CoT diagnosis
- CNN image analysis
- Multilingual UI
- Themes and application modes
- Session state
- Reconciliation
- Navigation

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from __future__ import annotations


# =========================================================
# APPLICATION
# =========================================================

APP_NAME = "🥔 Aloo Sahayak 2.0"
APP_SHORT_NAME = "Aloo Sahayak"
APP_SUBTITLE = "AI Powered Potato Disease & Pest Management"
APP_VERSION = "2.0"

COPYRIGHT = "© 2026 MANIT Bhopal | AgriHub IIT Indore"
DEVELOPER = "MANIT Bhopal"

DEFAULT_PAGE_TITLE = APP_NAME
DEFAULT_ICON = "🥔"


# =========================================================
# ASSETS
# =========================================================

DEFAULT_LOGO = "assets/logo/logo.png"
DEFAULT_AVATAR = "assets/images/default_avatar.png"
DEFAULT_BACKGROUND = "assets/images/background.png"
POTATO_BANNER = "assets/images/potato_banner.png"
EMPTY_STATE_IMAGE = "assets/images/empty_state.png"


# =========================================================
# BACKEND CONFIGURATION
# =========================================================

API_BASE_URL = "http://127.0.0.1:8000"

API_TIMEOUT = 180
API_CONNECT_TIMEOUT = 15

# Keep API paths relative. The API service should combine
# these paths with API_BASE_URL.


# =========================================================
# AUTHENTICATION ENDPOINTS
# =========================================================

AUTH_ENDPOINTS = {
    "login": "/login",
    "verify_login_otp": "/verify-login-otp",

    "register": "/signup",
    "send_otp": "/signup",
    "verify_otp": "/verify-signup-otp",
    "resend_otp": "/resend-otp",

    "logout": "/logout",
    "profile": "/profile/",
    "refresh": "/refresh-token",

    "forgot_password": "/forgot-password",
    "verify_reset_otp": "/verify-reset-otp",
    "reset_password": "/reset-password",
}


# =========================================================
# SEARCH / RAG ENDPOINTS
# =========================================================

# Both search and follow-up currently use the same backend
# chat endpoint. Keep both keys because existing frontend
# services may access them independently.

# The active FastAPI backend exposes chat messages under a chat ID:
# POST /api/chats/{chat_id}/messages
#
# Follow-up RAG requests use this endpoint so the backend can load the
# persisted conversation history and attach source_documents to its response.
# Keep SEARCH_ENDPOINTS below for compatibility with older search modules.

CHAT_ENDPOINTS = {
    "messages": "/api/chats/{chat_id}/messages",
    "history": "/api/chats/{chat_id}/messages",
    "create": "/api/chats",
}

FOLLOWUP_ENDPOINTS = {
    "send": "/api/chats/{chat_id}/messages",
}

SEARCH_ENDPOINTS = {
    "search": "/api/chat",
    # Retained as a legacy alias. New follow-up chat code uses
    # FOLLOWUP_ENDPOINTS["send"] and supplies the active chat ID.
    "followup": "/api/chat",
}


# =========================================================
# IMAGE ANALYSIS / CNN ENDPOINTS
# =========================================================

# Existing image-analysis endpoint used by the frontend.
#
# CNN analysis is independent of Dynamic CoT.
# The diagnosis service must continue to call this endpoint
# with trigger_rag=False for independent CNN inference.

IMAGE_ENDPOINTS = {
    "analyze": "/api/analyze-image",
}

CNN_ENDPOINTS = {
    "analyze": "/api/analyze-image",
}


# =========================================================
# LEGACY DIAGNOSTIC ENDPOINTS
# =========================================================

# Retained for compatibility with existing diagnostic
# services and older frontend workflows.
#
# Do not remove these keys while legacy modules still import
# or reference them.

DIAGNOSTIC_ENDPOINTS = {
    "crop_details": "/diagnosis/crop-details",
    "questions": "/diagnosis/questions",
    "analyze": "/diagnosis/analyze",
    "result": "/diagnosis/result",

    # Existing session-based diagnosis route.
    "cot_sessions": "/diagnosis/sessions",
}


# =========================================================
# DYNAMIC COT ENDPOINTS
# =========================================================

# These paths are based on the current services/diagnosis.py
# implementation.
#
# Dynamic CoT is workbook-driven.
# The backend determines the current question and next step.
#
# Do not hardcode question sequences in this constants file.

DYNAMIC_COT_ENDPOINTS = {
    # POST /diagnosis/sessions
    "start": "/diagnosis/sessions",

    # GET /diagnosis/sessions/{session_id}
    "session": "/diagnosis/sessions/{session_id}",

    # POST /diagnosis/sessions/{session_id}/answers
    "answer": "/diagnosis/sessions/{session_id}/answers",

    # POST /diagnosis/sessions/{session_id}/image
    "image": "/diagnosis/sessions/{session_id}/image",

    # GET /diagnosis/sessions/{session_id}/result
    "result": "/diagnosis/sessions/{session_id}/result",

    # DELETE /diagnosis/sessions/{session_id}
    "delete": "/diagnosis/sessions/{session_id}",
}


# =========================================================
# VOICE ENDPOINTS
# =========================================================

VOICE_ENDPOINTS = {
    "speech_to_text": "/voice/speech-to-text",
    "text_to_speech": "/voice/text-to-speech",
}


# =========================================================
# HISTORY ENDPOINTS
# =========================================================

HISTORY_ENDPOINTS = {
    "history": "/history",
    "delete": "/history/delete",
    "export": "/history/export",
}


# =========================================================
# WEATHER
# =========================================================

WEATHER_ENDPOINT = "/weather"


# =========================================================
# LANGUAGES
# =========================================================

# Dictionary format:
#     Display language name : locale code
#
# Example:
#     "हिन्दी": "hi"
#
# Locale files:
#     frontend/locales/en.json
#     frontend/locales/hi.json
#     frontend/locales/bn.json
#     etc.

LANGUAGES = {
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

LANGUAGE_CODE_TO_NAME = {
    code: language_name
    for language_name, code in LANGUAGES.items()
}

SUPPORTED_LANGUAGE_CODES = list(LANGUAGES.values())
SUPPORTED_LANGUAGE_NAMES = list(LANGUAGES.keys())

DEFAULT_LANGUAGE = "English"
DEFAULT_LANGUAGE_CODE = "en"


def get_language_code(language: str | None) -> str:
    """
    Convert a language display name or locale code into
    its supported locale code.

    Examples:
        English -> en
        हिन्दी  -> hi
        hi      -> hi

    Unknown values fall back to English.
    """

    if not language:
        return DEFAULT_LANGUAGE_CODE

    value = str(language).strip()

    if value in LANGUAGES:
        return LANGUAGES[value]

    if value in LANGUAGE_CODE_TO_NAME:
        return value

    return DEFAULT_LANGUAGE_CODE


def get_language_name(language: str | None) -> str:
    """
    Convert a supported locale code or display name into
    the display language name.

    Unknown values fall back to English.
    """

    if not language:
        return DEFAULT_LANGUAGE

    value = str(language).strip()

    if value in LANGUAGES:
        return value

    if value in LANGUAGE_CODE_TO_NAME:
        return LANGUAGE_CODE_TO_NAME[value]

    return DEFAULT_LANGUAGE


def is_supported_language(language: str | None) -> bool:
    """Return True if the language name or code is supported."""

    if not language:
        return False

    value = str(language).strip()

    return (
        value in LANGUAGES
        or value in LANGUAGE_CODE_TO_NAME
    )


# =========================================================
# TRANSLATION CONFIGURATION
# =========================================================

LOCALES_DIRECTORY = "locales"
LOCALE_FILE_EXTENSION = ".json"

MULTILINGUAL_CONFIG = {
    "ui_translation_enabled": True,
    "answer_translation_enabled": True,
    "english_answer_toggle_enabled": True,
    "virtual_keyboard_enabled": True,
    "answer_follows_ui_language": True,
}


# =========================================================
# ANSWER LANGUAGE OPTIONS
# =========================================================

ANSWER_LANGUAGE_OPTIONS = {
    "Follow App Language": "auto",
    **LANGUAGES,
}

DEFAULT_ANSWER_LANGUAGE = "auto"


# =========================================================
# THEMES
# =========================================================

THEMES = {
    "Light": "light",
    "Dark": "dark",
}

DEFAULT_THEME = "Light"


def get_theme_value(theme: str | None) -> str:
    """
    Normalize a theme label or value.

    Supported:
        Light / light
        Dark / dark
    """

    if not theme:
        return THEMES[DEFAULT_THEME]

    value = str(theme).strip().lower()

    if value in ("dark", "light"):
        return value

    for label, theme_value in THEMES.items():
        if value == label.lower():
            return theme_value

    return THEMES[DEFAULT_THEME]


# =========================================================
# APPLICATION MODES
# =========================================================

MODES = {
    "Search Mode": "search",
    "Diagnostic Mode": "diagnostic",
}

DEFAULT_MODE = "Search Mode"


# =========================================================
# SUPPORTED FEATURES
# =========================================================

SUPPORTED_FEATURES = {
    "voice": True,
    "multilingual": True,
    "dark_mode": True,
    "offline_mode": True,
    "weather": False,
    "expert_chat": False,
    "history": True,
    "image_upload": True,
    "virtual_keyboard": True,
    "answer_language_toggle": True,
}


# =========================================================
# FILE UPLOAD CONFIGURATION
# =========================================================

ALLOWED_IMAGE_TYPES = [
    "jpg",
    "jpeg",
    "png",
    "webp",
]

MAX_IMAGE_SIZE_MB = 10
MAX_IMAGE_SIZE_BYTES = MAX_IMAGE_SIZE_MB * 1024 * 1024


# =========================================================
# DISEASE KNOWLEDGE BASE
# =========================================================

# This is the broader disease list retained for the
# knowledge base, RAG and diagnostic workflow.
#
# IMPORTANT:
# This list is NOT the CNN model's class list.
#
# Dynamic CoT may identify conditions outside the CNN's
# eight-class classification scope.

DISEASE_CLASSES = [
    "Healthy",
    "Early Blight",
    "Late Blight",
    "Black Scurf",
    "Blackleg",
    "Brown Rot",
    "Common Scab",
    "Dry Rot",
    "Pink Rot",
    "Powdery Scab",
    "Soft Rot",
    "Lenticel Rot",
]


# =========================================================
# EXACT CNN MODEL CLASS SCOPE
# =========================================================

# Keep this list aligned with the trained ConvNeXt-Tiny
# model's output class mapping.
#
# Do not add Dynamic CoT-only conditions here unless the
# CNN model is retrained with those classes.

CNN_CLASS_NAMES = [
    "Black Scurf",
    "Blackleg",
    "Common Scab",
    "Dry Rot",
    "Pink Rot",
    "Early Blight",
    "Healthy",
    "Late Blight",
]

CNN_NUM_CLASSES = len(CNN_CLASS_NAMES)

CNN_CLASS_NAME_ALIASES = {
    "Potato___Early_blight": "Early Blight",
    "Potato___Late_blight": "Late Blight",
    "Potato___healthy": "Healthy",
}


def normalize_cnn_class_name(class_name: str | None) -> str | None:
    """
    Normalize model output labels to the canonical CNN
    display labels.

    Examples:
        Potato___Early_blight -> Early Blight
        Potato___Late_blight  -> Late Blight
        Potato___healthy      -> Healthy

    Unknown labels are returned unchanged after trimming.
    """

    if class_name is None:
        return None

    value = str(class_name).strip()

    if not value:
        return None

    if value in CNN_CLASS_NAME_ALIASES:
        return CNN_CLASS_NAME_ALIASES[value]

    return value


# =========================================================
# CONFIDENCE CONFIGURATION
# =========================================================

CONFIDENCE_COLORS = {
    "very_low": "#DC2626",
    "low": "#EF4444",
    "medium": "#F59E0B",
    "high": "#10B981",
    "very_high": "#059669",
}

# Experimental review threshold only.
#
# This is not a validated disease probability threshold.
# CNN softmax scores are not calibrated probabilities.
#
# Keep this value aligned with the reconciliation service.

CNN_LOW_CONFIDENCE_THRESHOLD = 65.0


# =========================================================
# SEVERITY COLORS
# =========================================================

SEVERITY_COLORS = {
    "Low": "#10B981",
    "Medium": "#F59E0B",
    "High": "#EF4444",
    "Critical": "#B91C1C",
}


# =========================================================
# SESSION KEYS
# =========================================================

# Existing key names are preserved to avoid breaking
# imports and session-state references in other modules.
#
# New keys support independent CNN, Dynamic CoT and
# reconciliation state.

SESSION_KEYS = {

    # -----------------------------------------------------
    # Authentication
    # -----------------------------------------------------

    "logged_in": "logged_in",
    "username": "username",
    "email": "email",
    "user_id": "user_id",
    "access_token": "access_token",
    "refresh_token": "refresh_token",

    # -----------------------------------------------------
    # Application preferences
    # -----------------------------------------------------

    "language": "language",
    "answer_language": "answer_language",
    "translate_answer": "translate_answer",
    "virtual_keyboard_enabled": "virtual_keyboard_enabled",
    "keyboard_language": "keyboard_language",
    "theme": "theme",
    "mode": "mode",

    # -----------------------------------------------------
    # Chat
    # -----------------------------------------------------

    "chat_history": "chat_history",
    "current_chat": "current_chat",
    "history": "history",

    # -----------------------------------------------------
    # Upload
    # -----------------------------------------------------

    "uploaded_image": "uploaded_image",

    # -----------------------------------------------------
    # Existing diagnostic state
    # -----------------------------------------------------

    "crop_details": "crop_details",
    "diagnostic_answers": "diagnostic_answers",
    "diagnostic_result": "diagnostic_result",

    # -----------------------------------------------------
    # Search
    # -----------------------------------------------------

    "search_result": "search_result",

    # -----------------------------------------------------
    # Voice
    # -----------------------------------------------------

    "voice_enabled": "voice_enabled",

    # -----------------------------------------------------
    # Navigation
    # -----------------------------------------------------

    "current_page": "current_page",

    # -----------------------------------------------------
    # Integrated diagnostic workflow
    # -----------------------------------------------------

    "diagnostic_stage": "diagnostic_stage",
    "diagnostic_workflow_status": "diagnostic_workflow_status",

    # -----------------------------------------------------
    # Independent CNN state
    # -----------------------------------------------------

    "cnn_result": "cnn_result",
    "cnn_completed": "cnn_completed",
    "cnn_error": "cnn_error",

    # CNN-specific chat and upload state
    "cnn_chat_id": "dynamic_cot_cnn_chat_id",
    "cnn_image": "dynamic_cot_cnn_image",

    # -----------------------------------------------------
    # Dynamic CoT state
    # -----------------------------------------------------

    "cot_session_id": "dynamic_cot_session_id",
    "cot_route": "cot_route",
    "cot_current_question": "dynamic_cot_current_prompt",
    "cot_questions": "cot_questions",
    "cot_answers": "dynamic_cot_answer_history",
    "cot_result": "dynamic_cot_final_result",
    "cot_completed": "dynamic_cot_completed",
    "cot_error": "dynamic_cot_error",

    # -----------------------------------------------------
    # Dynamic CoT UI state
    # -----------------------------------------------------

    "cot_image": "dynamic_cot_evidence_image",
    "cot_image_name": "dynamic_cot_image_name",
    "cot_image_done": "dynamic_cot_image_done",

    "cot_route_choice": "dynamic_cot_route_choice",
    "cot_multi_answer": "dynamic_cot_multi_answer",
    "cot_single_answer": "dynamic_cot_single_answer",

    # -----------------------------------------------------
    # Picture and text help
    # -----------------------------------------------------

    "cot_picture_help": "cot_picture_help",
    "cot_text_help": "cot_text_help",

    # -----------------------------------------------------
    # Reconciliation
    # -----------------------------------------------------

    "reconciliation_result": "reconciliation_result",
    "reconciliation_completed": "reconciliation_completed",
    "reconciliation_error": "reconciliation_error",

    # -----------------------------------------------------
    # Complete diagnosis report
    # -----------------------------------------------------

    "complete_diagnosis_report": "complete_diagnosis_report",

    # -----------------------------------------------------
    # Field observation and plant parts
    # -----------------------------------------------------

    "field_observation": "dynamic_cot_field_observation",
    "affected_plant_parts": "affected_plant_parts",
}


# =========================================================
# DYNAMIC COT SESSION KEY ALIASES
# =========================================================

# These keys exactly match the current diagnostic_mode.py
# workflow state names.
#
# Use these aliases when accessing the integrated workflow.
# Do not rename the underlying session-state strings.

DYNAMIC_COT_SESSION_KEYS = {
    "session_id": "dynamic_cot_session_id",
    "chat_id": "dynamic_cot_cnn_chat_id",
    "prompt": "dynamic_cot_current_prompt",
    "result": "dynamic_cot_final_result",
    "cnn": "dynamic_cot_cnn_result",
    "cnn_error": "dynamic_cot_cnn_error",
    "cot_history": "dynamic_cot_answer_history",
    "field_observation": "dynamic_cot_field_observation",
    "image_name": "dynamic_cot_image_name",
    "image_done": "dynamic_cot_image_done",
    "complete": "dynamic_cot_completed",
    "error": "dynamic_cot_error",
}


# =========================================================
# ICONS
# =========================================================

ICONS = {
    "home": "🏠",
    "search": "🔍",
    "diagnostic": "🩺",
    "upload": "📷",
    "voice": "🎤",
    "history": "📜",
    "profile": "👤",
    "logout": "🚪",
    "settings": "⚙️",
    "language": "🌐",
    "theme": "🌙",
    "keyboard": "⌨️",
    "translate": "🌐",
    "treatment": "💊",
    "fertilizer": "🌱",
    "disease": "🦠",
    "confidence": "📊",
    "success": "✅",
    "warning": "⚠️",
    "error": "❌",
    "info": "ℹ️",
    "cnn": "🧠",
    "cot": "🌿",
    "reconciliation": "🔍",
    "report": "📋",
}


# =========================================================
# FOOTER
# =========================================================

FOOTER_TEXT = (
    "© 2026 Aloo Sahayak 2.0 | "
    "Developed at MANIT Bhopal "
    "under AgriHub IIT Indore"
)


# =========================================================
# PAGE ROUTING
# =========================================================

PAGES = {
    "signup": "signup",
    "login": "login",
    "forgot_password": "forgot_password",

    "home": "home",
    "search": "search_mode",
    "diagnostic": "diagnostic_mode",

    "result": "result",
    "history": "history",
    "profile": "profile",
    "settings": "settings",
}


# =========================================================
# LOADING MESSAGES
# =========================================================

LOADING_MESSAGES = [
    "Loading AI models...",
    "Analyzing uploaded image...",
    "Detecting potato disease...",
    "Retrieving agricultural knowledge...",
    "Generating treatment recommendations...",
    "Preparing response...",
]


# =========================================================
# LEGACY DIAGNOSTIC WORKFLOW
# =========================================================

# Retained for backward compatibility with existing
# diagnostic modules.
#
# This list does not control the workbook-driven Dynamic
# CoT question sequence.

DIAGNOSTIC_STEPS = [
    "Crop Details",
    "Image + Observation",
    "Symptom Questions",
    "Review",
    "Analysis",
    "Diagnosis",
]

DIAGNOSTIC_STEP_COUNT = len(DIAGNOSTIC_STEPS)

DIAGNOSTIC_OPTIONAL_STEPS = {
    0,
    1,
}

DIAGNOSTIC_REQUIRED_STEPS = {
    2,
}

DIAGNOSTIC_RESULT_STEP = 5


# =========================================================
# INTEGRATED CNN + DYNAMIC COT WORKFLOW
# =========================================================

# These are frontend navigation stages only.
#
# They do not define or replace the backend's workbook-
# driven questions.
#
# The backend remains responsible for:
# - Wilting condition
# - Growth condition
# - Route selection
# - Help popups
# - Affected plant parts
# - General questions
# - Optional image step
# - Adaptive condition-specific questions
# - Final result

INTEGRATED_DIAGNOSTIC_STEPS = [
    "Crop Details",
    "Image & Field Observation",
    "Independent CNN Analysis",
    "Dynamic CoT Route Selection",
    "Picture & Text Help",
    "Affected Plant Parts",
    "Adaptive Symptom Questions",
    "Review Answers",
    "CNN–CoT Reconciliation",
    "Final Diagnosis Report",
]

INTEGRATED_DIAGNOSTIC_STEP_COUNT = len(
    INTEGRATED_DIAGNOSTIC_STEPS
)

INTEGRATED_DIAGNOSTIC_INITIAL_STAGE = 0

INTEGRATED_DIAGNOSTIC_RESULT_STAGE = (
    INTEGRATED_DIAGNOSTIC_STEP_COUNT - 1
)


# =========================================================
# DYNAMIC COT ROUTE LABELS
# =========================================================

# Backend route IDs must remain I, II, III, IV, V and VI.
# These descriptions are for frontend display only.

DYNAMIC_COT_ROUTE_DESCRIPTIONS = {
    "I": "Stunted crop — with or without wilting",
    "II": "Stunted crop — no wilting",
    "III": "Normal growth — with wilting",
    "IV": (
        "Normal growth — no wilting, "
        "with an abnormal growth habit"
    ),
    "V": "Normal growth — symptoms on stems and leaves",
    "VI": (
        "Normal growth — symptoms only "
        "on leaves and/or tubers"
    ),
}


# =========================================================
# RECONCILIATION STATUS LABELS
# =========================================================

RECONCILIATION_STATUS_LABELS = {
    "AGREEMENT": "CNN and CoT agree",
    "AGREEMENT_PROVISIONAL": "Provisional agreement",
    "DISAGREEMENT": "CNN and CoT differ",
    "LOW_CNN_CONFIDENCE": "CNN confidence requires review",
    "COT_OUTSIDE_CNN_SCOPE": (
        "CoT finding is outside CNN class scope"
    ),
    "CNN_UNAVAILABLE": "CNN analysis unavailable",
    "INSUFFICIENT_EVIDENCE": (
        "Insufficient diagnostic evidence"
    ),
}


# =========================================================
# MULTILINGUAL DIAGNOSTIC CONFIGURATION
# =========================================================

DIAGNOSIS_UI_LANGUAGE_ENABLED = True
DIAGNOSIS_ANSWER_LANGUAGE_ENABLED = True
DIAGNOSIS_VIRTUAL_KEYBOARD_ENABLED = True


# =========================================================
# TRANSLATION FALLBACK
# =========================================================

TRANSLATION_FALLBACK_LANGUAGE = "en"


# =========================================================
# LANGUAGE LABELS
# =========================================================

LANGUAGE_LABEL = "Language"
ANSWER_LANGUAGE_LABEL = "Answer Language"
FOLLOW_APP_LANGUAGE = "Follow App Language"
