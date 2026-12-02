"""Export all cleaned benchmark metadata to the master Excel workbook."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from evaluation.configs.config import FILTERED_DATASET_PATH, MASTER_EXCEL_PATH, MASTER_SHEET, ensure_output_directories
from evaluation.exporters._common import load_dataset, write_workbook

MASTER_COLUMNS = (
    ("Question ID", "question_id"), ("Question", "question"),
    ("Ground Truth", "ground_truth"), ("Reference Context", "reference_context"),
    ("Category", "category"), ("Difficulty", "difficulty"),
    ("Expected Answer Type", "expected_answer_type"), ("Source PDF", "source_pdf"),
    ("Chunk ID", "chunk_id"), ("Chunk Length", "chunk_length"),
    ("Generated Model", "generated_model"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the master benchmark workbook.")
    parser.add_argument("--input", type=Path, default=FILTERED_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=MASTER_EXCEL_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        ensure_output_directories()
        path = write_workbook(load_dataset(args.input), MASTER_COLUMNS, args.output, MASTER_SHEET)
        logging.info("Master workbook saved to %s", path)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        logging.error("Master export failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
