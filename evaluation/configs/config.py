"""
===========================================================================
Project : Potato Disease Helper RAG Chatbot (Phase-II)
Module  : evaluation.configs.config
Purpose : Central configuration for benchmark generation and evaluation.
===========================================================================
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable


try:
    from dotenv import load_dotenv

except ImportError:

    # The configuration remains importable without python-dotenv.
    def load_dotenv() -> bool:
        return False


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"

MULTILINGUAL_DIR = DATA_DIR / "multilingual"


CHUNKS_PATH = MULTILINGUAL_DIR / "chunks.pkl"

METADATA_PATH = MULTILINGUAL_DIR / "metadata.pkl"

FAISS_INDEX_PATH = MULTILINGUAL_DIR / "index_bgem3.faiss"


# ============================================================
# Evaluation output directories
# ============================================================

EVALUATION_DIR = PROJECT_ROOT / "evaluation"

OUTPUT_DIR = EVALUATION_DIR / "outputs"

JSON_OUTPUT_DIR = OUTPUT_DIR / "json"

EXCEL_OUTPUT_DIR = OUTPUT_DIR / "excel"

REPORT_OUTPUT_DIR = OUTPUT_DIR / "reports"

LOG_OUTPUT_DIR = OUTPUT_DIR / "logs"


# ============================================================
# Evaluation dataset paths
# ============================================================

RAW_DATASET_PATH = (
    JSON_OUTPUT_DIR / "raw_dataset.json"
)

FILTERED_DATASET_PATH = (
    JSON_OUTPUT_DIR / "filtered_dataset.json"
)


# ============================================================
# Excel output paths
# ============================================================

MASTER_EXCEL_PATH = (
    EXCEL_OUTPUT_DIR / "benchmark_master.xlsx"
)

RAGAS_EXCEL_PATH = (
    EXCEL_OUTPUT_DIR / "ragas_dataset.xlsx"
)

DEEPEVAL_EXCEL_PATH = (
    EXCEL_OUTPUT_DIR / "deepeval_dataset.xlsx"
)


# ============================================================
# Evaluation result paths
# ============================================================

RAGAS_RESULTS_PATH = (
    REPORT_OUTPUT_DIR / "ragas_results.csv"
)

DEEPEVAL_RESULTS_PATH = (
    REPORT_OUTPUT_DIR / "deepeval_results.csv"
)

LLM_COMPARISON_PATH = (
    REPORT_OUTPUT_DIR / "llm_comparison.xlsx"
)


# ============================================================
# Quality control reports
# ============================================================

DUPLICATE_REPORT_PATH = (
    JSON_OUTPUT_DIR / "duplicate_report.json"
)

QUALITY_REJECTION_REPORT_PATH = (
    JSON_OUTPUT_DIR / "quality_rejections.json"
)


# ============================================================
# Logs
# ============================================================

GENERATION_LOG = (
    LOG_OUTPUT_DIR / "generation.log"
)

FILTER_LOG = (
    LOG_OUTPUT_DIR / "filtering.log"
)

RAGAS_LOG = (
    LOG_OUTPUT_DIR / "ragas.log"
)

DEEPEVAL_LOG = (
    LOG_OUTPUT_DIR / "deepeval.log"
)


# ============================================================
# Directory helper functions
# ============================================================

def ensure_output_directories() -> None:
    """
    Create evaluation output folders when a writer
    is about to use them.
    """

    for directory in (

        JSON_OUTPUT_DIR,

        EXCEL_OUTPUT_DIR,

        REPORT_OUTPUT_DIR,

        LOG_OUTPUT_DIR,

    ):

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


def missing_input_paths() -> Iterable[Path]:
    """
    Return known input paths that are currently absent.
    """

    return (

        path

        for path in (

            CHUNKS_PATH,

            METADATA_PATH,

            FAISS_INDEX_PATH,

        )

        if not path.exists()
    )


# ============================================================
# OpenAI generation settings
# ============================================================

OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY"
)

OPENAI_MODEL = "gpt-4.1"

OPENAI_TEMPERATURE = 0.2

MAX_RETRIES = 5

BASE_RETRY_DELAY = 2.0

MAX_RETRY_DELAY = 60.0

REQUEST_TIMEOUT = 120.0


# ============================================================
# Evaluator model
# ============================================================

EVALUATOR_MODEL = OPENAI_MODEL


# ============================================================
# Embedding model
# ============================================================

OPENAI_EMBEDDING_MODEL = (
    "text-embedding-3-small"
)


# ============================================================
# DeepEval configuration
# ============================================================

DEEPEVAL_THRESHOLD = 0.7


# ============================================================
# RAG Backend configuration
# ============================================================

# Set these two values to the module and callable used
# by your existing Hybrid RAG backend.
#
# Example:
#
# backend.hybrid_rag
# retrieve

RAG_BACKEND_MODULE = os.getenv(

    "RAG_BACKEND_MODULE",

    "backend.hybrid_rag",

)

RAG_RETRIEVE_FUNCTION = os.getenv(

    "RAG_RETRIEVE_FUNCTION",

    "retrieve",

)


# ============================================================
# Benchmark dataset contract
# ============================================================

QUESTIONS_PER_CHUNK = 5


QUESTION_TYPES = [

    "Disease Diagnosis",

    "Cause",

    "Treatment",

    "Prevention",

    "Farmer Conversational",

]


# The first five are emitted by MASTER_PROMPT.
#
# The remaining categories are reserved for category-specific
# templates in benchmark_prompts.py and later pipeline stages.

VALID_CATEGORIES = [

    *QUESTION_TYPES,

    "Weather/Environmental Conditions",

    "Nutrient Management",

    "Storage Management",

    "Pest Management",

    "Reasoning",

    "Comparison",

    "Multi-hop Reasoning",

]


VALID_DIFFICULTY = [

    "Easy",

    "Medium",

    "Hard",

]


# ============================================================
# Chunk and cleaning settings
# ============================================================

MIN_CHUNK_LENGTH = 250

MAX_CHUNK_LENGTH = 2500


SIMILARITY_THRESHOLD = 0.95


# ============================================================
# BGE-M3 Embedding configuration
# ============================================================

USE_BGE_M3 = True

BGE_M3_MODEL_NAME = (
    "BAAI/bge-m3"
)

BGE_USE_FP16 = False

EMBEDDING_BATCH_SIZE = 16


# ============================================================
# Dataset quality requirements
# ============================================================

MIN_QUESTION_LENGTH = 12

MIN_GROUND_TRUTH_LENGTH = 60

MIN_REFERENCE_CONTEXT_LENGTH = 20


REMOVE_EMPTY_FIELDS = True

REMOVE_DUPLICATE_QUESTIONS = True


# ============================================================
# Evaluation and export settings
# ============================================================

MASTER_SHEET = (
    "Master Benchmark"
)

RAGAS_SHEET = (
    "RAGAS Format"
)

DEEPEVAL_SHEET = (
    "DeepEval Format"
)


# ============================================================
# Retrieval settings
# ============================================================

TOP_K_RETRIEVAL = 5

ENABLE_RERANKER = True

ENABLE_BM25 = True

ENABLE_FAISS = True


# ============================================================
# LLM MODELS FOR COMPARISON
# ============================================================

LLM_MODELS = {

    "GPT-5.5": "gpt-5.5",

    "GPT-4.1": "gpt-4.1",

    "GPT-4o": "gpt-4o",

    "GPT-4o-mini": "gpt-4o-mini",

    
    # NEW:
    "GPT-OSS-20B": "openai/gpt-oss-20b",

}


# ============================================================
# Reproducibility and logging
# ============================================================

RANDOM_SEED = 42

PRINT_PROGRESS = True

VERBOSE = True

SAVE_INTERMEDIATE_RESULTS = True