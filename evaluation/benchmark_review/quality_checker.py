"""Deterministic quality checks for a cleaned benchmark dataset."""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from evaluation.configs.config import (
    FILTERED_DATASET_PATH,
    MIN_GROUND_TRUTH_LENGTH,
    MIN_QUESTION_LENGTH,
    MIN_REFERENCE_CONTEXT_LENGTH,
    QUALITY_REJECTION_REPORT_PATH,
    REMOVE_DUPLICATE_QUESTIONS,
    REMOVE_EMPTY_FIELDS,
    VALID_CATEGORIES,
    VALID_DIFFICULTY,
    ensure_output_directories,
)

logger = logging.getLogger(__name__)
REQUIRED_FIELDS = ("question", "ground_truth", "reference_context", "category", "difficulty", "expected_answer_type")


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def validate_record(record: Dict[str, Any]) -> List[str]:
    """Return every deterministic validation reason for one record."""
    errors: List[str] = []
    for field in REQUIRED_FIELDS:
        if not isinstance(record.get(field), str) or not record[field].strip():
            errors.append(f"missing_or_empty_{field}")
    if errors:
        return errors
    if len(record["question"].strip()) < MIN_QUESTION_LENGTH:
        errors.append("question_too_short")
    if len(record["ground_truth"].strip()) < MIN_GROUND_TRUTH_LENGTH:
        errors.append("ground_truth_too_short")
    if len(record["reference_context"].strip()) < MIN_REFERENCE_CONTEXT_LENGTH:
        errors.append("reference_context_too_short")
    if record["category"] not in VALID_CATEGORIES:
        errors.append("invalid_category")
    if record["difficulty"] not in VALID_DIFFICULTY:
        errors.append("invalid_difficulty")
    return errors


def filter_records(
    records: Sequence[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return accepted records and a rejection audit trail."""
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    seen_questions: set[str] = set()

    for record in records:
        if not isinstance(record, dict):
            rejected.append({"question_id": None, "reasons": ["record_is_not_an_object"]})
            continue
        reasons = validate_record(record)
        question_key = _normalise(str(record.get("question", "")))
        if REMOVE_DUPLICATE_QUESTIONS and question_key and question_key in seen_questions:
            reasons.append("exact_duplicate_question")
        if reasons:
            rejected.append({"question_id": record.get("question_id"), "reasons": reasons, "record": record})
            continue
        seen_questions.add(question_key)
        accepted.append(record)
    return accepted, rejected


def _load(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("Dataset JSON must contain a list of records.")
    return data


def _save(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Filter low-quality benchmark records.")
    parser.add_argument("--input", type=Path, default=FILTERED_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=FILTERED_DATASET_PATH)
    parser.add_argument("--report", type=Path, default=QUALITY_REJECTION_REPORT_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        ensure_output_directories()
        records = _load(args.input)
        accepted, rejected = filter_records(records)
        _save(accepted, args.output)
        _save(rejected, args.report)
        logger.info("Accepted %d/%d records; rejected %d.", len(accepted), len(records), len(rejected))
        return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        logger.error("Quality checking failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
