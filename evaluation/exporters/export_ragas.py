"""Export cleaned records in a RAGAS-friendly workbook format."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List

from evaluation.configs.config import FILTERED_DATASET_PATH, RAGAS_EXCEL_PATH, RAGAS_SHEET, ensure_output_directories
from evaluation.exporters._common import load_dataset, write_workbook

RAGAS_COLUMNS = (
    ("Question", "question"), ("Ground Truth", "ground_truth"),
    ("Contexts", "contexts"), ("Reference Context", "reference_context"),
    ("Category", "category"), ("Difficulty", "difficulty"),
    ("Question ID", "question_id"),
)


def to_ragas_rows(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Create rows with JSON-list contexts expected by common RAGAS loaders."""
    return [
        {
            "question": item["question"],
            "ground_truth": item["ground_truth"],
            "contexts": [item["reference_context"]],
            "reference_context": item["reference_context"],
            "category": item["category"],
            "difficulty": item["difficulty"],
            "question_id": item.get("question_id", ""),
        }
        for item in records
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the RAGAS benchmark workbook.")
    parser.add_argument("--input", type=Path, default=FILTERED_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=RAGAS_EXCEL_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        ensure_output_directories()
        path = write_workbook(to_ragas_rows(load_dataset(args.input)), RAGAS_COLUMNS, args.output, RAGAS_SHEET)
        logging.info("RAGAS workbook saved to %s", path)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError) as exc:
        logging.error("RAGAS export failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
