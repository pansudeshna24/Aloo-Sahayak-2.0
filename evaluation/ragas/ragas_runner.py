"""Run RAGAS metrics over answers produced by the configured Hybrid RAG backend."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from evaluation.configs.config import FILTERED_DATASET_PATH, RAGAS_RESULTS_PATH, ensure_output_directories
from evaluation.rag_adapter import HybridRAGAdapter

logger = logging.getLogger(__name__)


def load_records(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("Filtered dataset must be a JSON list.")
    return data


def collect_rag_outputs(records: List[Dict[str, Any]], adapter: HybridRAGAdapter) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for index, item in enumerate(records, start=1):
        try:
            response = adapter.ask(item["question"])
            rows.append({
                "question_id": item.get("question_id", ""), "question": item["question"],
                "answer": response.answer, "contexts": response.contexts,
                "ground_truth": item["ground_truth"], "category": item.get("category", ""),
                "difficulty": item.get("difficulty", ""), "error": "",
            })
        except Exception as exc:
            logger.exception("RAG call failed for record %d.", index)
            rows.append({
                "question_id": item.get("question_id", ""), "question": item.get("question", ""),
                "answer": "", "contexts": [], "ground_truth": item.get("ground_truth", ""),
                "category": item.get("category", ""), "difficulty": item.get("difficulty", ""),
                "error": str(exc),
            })
    return rows


def evaluate_rows(rows: List[Dict[str, Any]]) -> Any:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
    except ImportError as exc:
        raise RuntimeError("Install RAGAS dependencies: pip install 'ragas>=0.2,<0.3' datasets") from exc

    valid_rows = [row for row in rows if not row["error"]]
    if not valid_rows:
        raise RuntimeError("No successful RAG responses are available for RAGAS evaluation.")
    result = evaluate(
        Dataset.from_list(valid_rows),
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    dataframe = result.to_pandas()
    return dataframe


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation against the Hybrid RAG backend.")
    parser.add_argument("--input", type=Path, default=FILTERED_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=RAGAS_RESULTS_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        ensure_output_directories()
        rows = collect_rag_outputs(load_records(args.input), HybridRAGAdapter())
        dataframe = evaluate_rows(rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_csv(args.output, index=False, encoding="utf-8")
        logger.info("RAGAS results saved to %s", args.output)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError) as exc:
        logger.error("RAGAS evaluation failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
