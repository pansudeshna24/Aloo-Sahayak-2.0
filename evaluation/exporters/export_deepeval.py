"""Export cleaned records in a DeepEval Goldens-compatible workbook format."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List

from evaluation.configs.config import DEEPEVAL_EXCEL_PATH, DEEPEVAL_SHEET, FILTERED_DATASET_PATH, ensure_output_directories
from evaluation.exporters._common import load_dataset, write_workbook

DEEPEVAL_COLUMNS = (
    ("Input", "input"), ("Expected Output", "expected_output"),
    ("Retrieval Context", "retrieval_context"), ("Context", "context"),
    ("Additional Metadata", "additional_metadata"), ("Question ID", "question_id"),
)


def to_deepeval_rows(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Create rows matching DeepEval's input/expected-output terminology."""
    return [
        {
            "input": item["question"],
            "expected_output": item["ground_truth"],
            "retrieval_context": [item["reference_context"]],
            "context": [item["reference_context"]],
            "additional_metadata": {
                "category": item["category"], "difficulty": item["difficulty"],
                "expected_answer_type": item["expected_answer_type"],
                "source_pdf": item.get("source_pdf"), "chunk_id": item.get("chunk_id"),
            },
            "question_id": item.get("question_id", ""),
        }
        for item in records
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the DeepEval benchmark workbook.")
    parser.add_argument("--input", type=Path, default=FILTERED_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEEPEVAL_EXCEL_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        ensure_output_directories()
        path = write_workbook(to_deepeval_rows(load_dataset(args.input)), DEEPEVAL_COLUMNS, args.output, DEEPEVAL_SHEET)
        logging.info("DeepEval workbook saved to %s", path)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError) as exc:
        logging.error("DeepEval export failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
