
"""
Configuration for Potato Disease Dynamic COT.

Supports:
- Six-route, route-first diagnostic filtering.
- Route-specific help popups.
- Candidate-aware general questions.
- Adaptive disease-specific question ranking.
- Optional image evidence.
- Excel-based diagnostic thresholds.
- Separate diagnostic response logging.

Existing constant names are retained for compatibility.
"""

from pathlib import Path


# =========================================================
# PROJECT PATHS
# =========================================================

# Project root:
# C:\potato_Disease_helper_RAG_Chatbot-phase2
PROJECT_ROOT = Path(__file__).resolve().parents[2]

COT_DATA_DIR = PROJECT_ROOT / "data" / "COT"

# Actual workbook currently used by the project.
WORKBOOK_PATH = (
    COT_DATA_DIR
    / "Potato_Leaf_Disease_Decision_Tree_Adaptive_All_32_Diseases_General_Questions_final.xlsx"
)

# Responses must never overwrite the source knowledge base.
RESPONSE_LOG_PATH = COT_DATA_DIR / "diagnostic_responses.xlsx"


# =========================================================
# EXCEL SHEET NAMES
# =========================================================

DECISION_SHEET = "Decision_Tree"
HELP_SHEET = "Help_Popups"

GENERAL_QUESTIONS_SHEET = "General_Questions"
QUESTION_METADATA_SHEET = "Question_Metadata"
DIAGNOSTIC_RESPONSES_SHEET = "Diagnostic_Responses"

# Compatibility aliases.
DECISION_TREE_SHEET = DECISION_SHEET
HELP_POPUPS_SHEET = HELP_SHEET


# =========================================================
# ROUTE-FIRST WORKFLOW
# =========================================================

EXPECTED_ROUTE_COUNT = 6

# Route selection narrows the initial candidate pool.
ROUTE_FILTERING_ENABLED = True

# Route selection must never independently confirm a disease.
ROUTE_SELECTION_CONFIRMS_DISEASE = False

# Apply plant-part filtering after route filtering.
PLANT_PART_FILTERING_ENABLED = True

# Route-specific help.
ROUTE_HELP_ENABLED = True
ENTRY_HELP_ENABLED = True
ENTRY_HELP_IMAGE_ROOT = PROJECT_ROOT / "assets" / "help"

# Initial diagnostic observations.
ENTRY_QUESTIONS = [
    "wilting",
    "growth",
]

# Ask about abnormal growth when the selected entry conditions require it.
ABNORMAL_GROWTH_QUESTION_ENABLED = True

# Empty route candidates must result in an inconclusive/out-of-scope result.
ALLOW_EMPTY_ROUTE_CANDIDATES = True


# =========================================================
# PLANT PARTS
# =========================================================

PART_OPTIONS = [
    "Leaves",
    "Stems",
    "Tubers",
    "Roots",
    "Whole plant",
]

WHOLE_PLANT_OPTION = "Whole plant"


# =========================================================
# ANSWER OPTIONS
# =========================================================

GENERAL_ANSWER_OPTIONS = [
    "Yes",
    "No",
    "Not sure",
    "Not observable",
]

DISEASE_ANSWER_OPTIONS = [
    "Yes",
    "No",
    "Not sure",
    "Not observable",
]

ANSWER_OPTIONS = DISEASE_ANSWER_OPTIONS

# These answers must never count as positive or negative evidence.
NEUTRAL_ANSWERS = {
    "Not sure",
    "Not observable",
}


# =========================================================
# GENERAL QUESTION SETTINGS
# =========================================================

GENERAL_QUESTIONS_ENABLED = True

# Maximum general questions asked in one session.
MAX_GENERAL_QUESTIONS = 2

# Re-rank general questions after every submitted answer.
RERANK_GENERAL_QUESTIONS_AFTER_EACH_ANSWER = True

# Candidate-aware general question filtering.
FILTER_GENERAL_QUESTIONS_BY_CANDIDATES = True
FILTER_GENERAL_QUESTIONS_BY_PLANT_PART = True
FILTER_GENERAL_QUESTIONS_BY_ROUTE = True

# Prevent asking an already answered general question again.
PREVENT_DUPLICATE_GENERAL_QUESTIONS = True


# General-question feature weights.
# These affect question ordering only.
# They are NOT disease probabilities or diagnostic confidence values.

GENERAL_QUESTION_FEATURE_WEIGHTS = {
    "MAIN_SYMPTOM_TYPE": 1.10,
    "STEM_SYMPTOM_TYPE": 1.00,
    "ROOT_SYMPTOM_TYPE": 1.00,
    "TUBER_SYMPTOM_TYPE": 1.00,
    "STEM_BASE_SYMPTOM": 0.95,
    "WHOLE_PLANT_CONDITION": 0.95,
    "VISIBLE_LESIONS": 1.20,
    "VISIBLE_FUNGAL_GROWTH": 1.00,
    "YELLOWING_PATTERN": 1.10,
    "SYMPTOM_DISTRIBUTION": 1.05,
    "FIELD_SYMPTOM_DISTRIBUTION": 0.85,
    "LEAF_AGE_DISTRIBUTION": 1.15,
}

GENERAL_QUESTION_MIN_SCORE = 0.15


# =========================================================
# DISEASE-SPECIFIC QUESTION PART WEIGHTS
# =========================================================

# These weights affect question ranking only.
# They do not remove farmer-selected plant parts or alter
# Excel confirmation thresholds.

DISEASE_QUESTION_PART_WEIGHTS = {
    "leaves": 1.25,
    "stems": 1.00,
    "roots": 1.00,
    "tubers": 1.00,
    "whole plant": 0.90,
}


# =========================================================
# DISEASE-SPECIFIC QUESTION SETTINGS
# =========================================================

DISEASE_QUESTIONS_ENABLED = True

# Normal maximum number of disease-specific questions.
MAX_QUESTIONS = 4

# Hard upper limit.
# A fifth question is reserved for useful clarification.
MAX_ADAPTIVE_QUESTIONS = 5

# Compatibility names.
MAX_DISEASE_QUESTIONS = MAX_QUESTIONS
MAX_TOTAL_DISEASE_QUESTIONS = MAX_QUESTIONS

# Re-rank disease-specific questions after every answer.
RERANK_DISEASE_QUESTIONS_AFTER_EACH_ANSWER = True

# Only active candidate diseases are eligible for questions.
FILTER_DISEASE_QUESTIONS_BY_CANDIDATES = True

# Exclude previously answered questions.
PREVENT_DUPLICATE_DISEASE_QUESTIONS = True

# Prefer questions that distinguish remaining candidates.
PREFER_DISCRIMINATIVE_QUESTIONS = True

# Minimum questions before considering early stopping.
MIN_QUESTIONS_BEFORE_STOP = 1

# Stop if no eligible unanswered question remains.
STOP_WHEN_NO_ELIGIBLE_QUESTIONS = True


# =========================================================
# DIAGNOSTIC CANDIDATE LIMITS
# =========================================================

# Maximum number of leading candidates used for targeted
# disease-specific question selection.
#
# IMPORTANT:
# This is a question-selection limit, not permission to
# permanently discard other route-compatible diseases.
#
# The engine must preserve the original route-compatible
# candidates so that it can recover or reassess alternatives
# if the leading candidates do not receive sufficient evidence.

MAX_QUESTION_CANDIDATES = 2

# Maximum number of leading candidates shown in the final result.
MAX_DIAGNOSTIC_CANDIDATES = 2

# Maximum number of final diagnoses.
MAX_DIAGNOSES = 1


# =========================================================
# EARLY STOPPING
# =========================================================

EARLY_STOPPING_ENABLED = True

# Never confirm a disease simply because one candidate remains.
SINGLE_CANDIDATE_AUTO_CONFIRM = False

# Require supporting evidence from disease-specific questions.
REQUIRE_DISEASE_SPECIFIC_EVIDENCE = True

# Use workbook confirmation thresholds.
USE_EXCEL_CONFIRMATION_THRESHOLDS = True

# Use workbook rule-out thresholds.
USE_EXCEL_RULE_OUT_THRESHOLDS = True

# Stop when no useful discriminative question remains.
STOP_WHEN_NO_DISCRIMINATIVE_QUESTION = True

# Always allow an uncertain result.
ALLOW_INCONCLUSIVE_RESULT = True


# =========================================================
# DIAGNOSTIC SCORING
# =========================================================

NO_PENALTY = 0.5
PRIOR_WEIGHT = 0.5

POSSIBLE_MIN_YES = 2

# Unknown answers must not increase or decrease disease scores.
NEUTRAL_ANSWER_SCORE = 0.0


# =========================================================
# IMAGE EVIDENCE SETTINGS
# =========================================================

# Image predictions are supporting evidence only.
IMAGE_EVIDENCE_IS_SUPPORTING_ONLY = True

# Image predictions must not independently confirm a disease.
IMAGE_CAN_CONFIRM_DISEASE = False


# =========================================================
# ADAPTIVE QUESTION RANKING
# =========================================================

LLM_TOP_QUESTIONS = 5

MIN_QUESTION_PRIORITY = 1
MAX_QUESTION_PRIORITY = 5

# Ranking weights.
RELEVANCE_WEIGHT = 0.40
PRIORITY_WEIGHT = 0.15
DISTINCTION_WEIGHT = 0.30
UNRESOLVED_WEIGHT = 0.15

TOTAL_RANKING_WEIGHT = (
    RELEVANCE_WEIGHT
    + PRIORITY_WEIGHT
    + DISTINCTION_WEIGHT
    + UNRESOLVED_WEIGHT
)

if abs(TOTAL_RANKING_WEIGHT - 1.0) > 0.0001:
    raise ValueError(
        "Question ranking weights must add up to 1.0."
    )

# Use workbook priority and current candidate evidence.
USE_WORKBOOK_QUESTION_PRIORITY = True

USE_CANDIDATE_RELEVANCE_IN_RANKING = True

USE_ANSWER_HISTORY_IN_RANKING = True

# Rank questions higher when their answers can distinguish
# between two or more remaining disease candidates.
USE_DISCRIMINATIVE_VALUE_IN_RANKING = True


# =========================================================
# OPTIONAL IMAGE INPUT
# =========================================================

IMAGE_UPLOAD_ENABLED = True

IMAGE_UPLOAD_OPTIONAL = True

IMAGE_SKIP_ALLOWED = True

IMAGE_QUALITY_CHECK_ENABLED = True

IMAGE_MIN_WIDTH = 128
IMAGE_MIN_HEIGHT = 128

# Image evidence contribution.
# This is a configured weighting parameter, not a calibrated probability.
IMAGE_EVIDENCE_WEIGHT = 0.15

# A classifier must be connected by the application.
# This configuration does not load a CNN or CLIP model itself.
IMAGE_CLASSIFIER_REQUIRED = False


# =========================================================
# FINAL DIAGNOSTIC RESULT
# =========================================================

SHOW_LEADING_DIAGNOSIS = True

SHOW_ALTERNATIVE_DIAGNOSES = True

SHOW_SUPPORTING_OBSERVATIONS = True

SHOW_CONTRADICTORY_OBSERVATIONS = True

SHOW_CONFIDENCE_AND_UNCERTAINTY = True

SHOW_IMAGE_EVIDENCE = True

SHOW_MANAGEMENT_GUIDANCE = True

SHOW_DIAGNOSTIC_DISCLAIMER = True


# =========================================================
# RESPONSE LOGGING
# =========================================================

SAVE_DIAGNOSTIC_RESPONSES = True

# Store responses separately from the knowledge-base workbook.
SEPARATE_RESPONSE_LOG = True

LOG_ROUTE_SELECTION = True

LOG_PLANT_PART_SELECTION = True

LOG_GENERAL_ANSWERS = True

LOG_DISEASE_ANSWERS = True

LOG_IMAGE_STATUS = True

LOG_FINAL_DIAGNOSIS = True


# =========================================================
# LEGACY COMPATIBILITY
# =========================================================

AUTO_CONFIRM_SINGLE_ROUTE = False

LEGACY_ROUTE_SELECTION_ENABLED = False


# =========================================================
# CONFIGURATION VALIDATION
# =========================================================

def validate_config():
    """Validate important Dynamic COT configuration settings."""

    if not COT_DATA_DIR.exists():
        raise FileNotFoundError(
            f"COT data directory does not exist: {COT_DATA_DIR}"
        )

    if not COT_DATA_DIR.is_dir():
        raise NotADirectoryError(
            f"COT data path is not a directory: {COT_DATA_DIR}"
        )

    if not WORKBOOK_PATH.is_file():
        raise FileNotFoundError(
            "Dynamic COT workbook not found: "
            f"{WORKBOOK_PATH}"
        )

    if MAX_GENERAL_QUESTIONS < 0:
        raise ValueError(
            "MAX_GENERAL_QUESTIONS cannot be negative."
        )

    if MAX_QUESTIONS < 1:
        raise ValueError(
            "MAX_QUESTIONS must be at least 1."
        )

    if MAX_ADAPTIVE_QUESTIONS < MAX_QUESTIONS:
        raise ValueError(
            "MAX_ADAPTIVE_QUESTIONS must be greater than "
            "or equal to MAX_QUESTIONS."
        )

    if MAX_QUESTION_CANDIDATES < 1:
        raise ValueError(
            "MAX_QUESTION_CANDIDATES must be at least 1."
        )

    if MAX_DIAGNOSTIC_CANDIDATES < 1:
        raise ValueError(
            "MAX_DIAGNOSTIC_CANDIDATES must be at least 1."
        )

    if MAX_DIAGNOSES < 1:
        raise ValueError(
            "MAX_DIAGNOSES must be at least 1."
        )

    if IMAGE_EVIDENCE_WEIGHT < 0:
        raise ValueError(
            "IMAGE_EVIDENCE_WEIGHT cannot be negative."
        )

    if abs(TOTAL_RANKING_WEIGHT - 1.0) > 0.0001:
        raise ValueError(
            "Question ranking weights must add up to 1.0."
        )

    return True


# =========================================================
# CONFIGURATION SUMMARY
# =========================================================

def get_config_summary():
    """Return the active Dynamic COT configuration."""

    return {
        "workbook_path": str(WORKBOOK_PATH),
        "response_log_path": str(RESPONSE_LOG_PATH),

        "route_filtering": ROUTE_FILTERING_ENABLED,
        "expected_routes": EXPECTED_ROUTE_COUNT,
        "plant_part_filtering": PLANT_PART_FILTERING_ENABLED,

        "general_question_reranking":
            RERANK_GENERAL_QUESTIONS_AFTER_EACH_ANSWER,

        "disease_question_reranking":
            RERANK_DISEASE_QUESTIONS_AFTER_EACH_ANSWER,

        "max_general_questions": MAX_GENERAL_QUESTIONS,

        "max_disease_questions": MAX_QUESTIONS,

        "max_adaptive_disease_questions":
            MAX_ADAPTIVE_QUESTIONS,

        "max_question_candidates":
            MAX_QUESTION_CANDIDATES,

        "max_diagnostic_candidates":
            MAX_DIAGNOSTIC_CANDIDATES,

        "max_diagnoses": MAX_DIAGNOSES,

        "early_stopping": EARLY_STOPPING_ENABLED,

        "optional_image_upload": IMAGE_UPLOAD_OPTIONAL,

        "image_can_confirm_disease":
            IMAGE_CAN_CONFIRM_DISEASE,

        "image_evidence_weight":
            IMAGE_EVIDENCE_WEIGHT,

        "response_logging": SAVE_DIAGNOSTIC_RESPONSES,
    }


# =========================================================
# VALIDATE CONFIGURATION ON IMPORT
# =========================================================

validate_config()
