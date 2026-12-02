"""Run per-sample DeepEval RAG metrics against the configured Hybrid RAG backend."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from evaluation.configs.config import DEEPEVAL_RESULTS_PATH, DEEPEVAL_THRESHOLD, EVALUATOR_MODEL, FILTERED_DATASET_PATH, ensure_output_directories
from evaluation.rag_adapter import HybridRAGAdapter

logger = logging.getLogger(__name__)


def load_records(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("Filtered dataset must be a JSON list.")
    return data


def metric_result(metric: Any, test_case: Any) -> Dict[str, Any]:
    try:
        metric.measure(test_case)
        return {"score": metric.score, "success": metric.success, "reason": getattr(metric, "reason", "") or ""}
    except Exception as exc:
        return {"score": "", "success": False, "reason": f"Metric error: {exc}"}


def evaluate_records(records: List[Dict[str, Any]], adapter: HybridRAGAdapter) -> List[Dict[str, Any]]:
    try:
        from deepeval.metrics import AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric, ContextualRelevancyMetric, FaithfulnessMetric
        from deepeval.test_case import LLMTestCase
    except ImportError as exc:
        raise RuntimeError("Install DeepEval: pip install deepeval") from exc

    rows: List[Dict[str, Any]] = []
    for index, item in enumerate(records, start=1):
        base = {"question_id": item.get("question_id", ""), "question": item.get("question", ""), "category": item.get("category", ""), "difficulty": item.get("difficulty", "")}
        try:
            response = adapter.ask(item["question"])
            test_case = LLMTestCase(
                input=item["question"], actual_output=response.answer,
                expected_output=item["ground_truth"], retrieval_context=response.contexts,
            )
            metrics = {
                "answer_relevancy": AnswerRelevancyMetric(threshold=DEEPEVAL_THRESHOLD, model=EVALUATOR_MODEL, include_reason=True),
                "faithfulness": FaithfulnessMetric(threshold=DEEPEVAL_THRESHOLD, model=EVALUATOR_MODEL, include_reason=True),
                "contextual_relevancy": ContextualRelevancyMetric(threshold=DEEPEVAL_THRESHOLD, model=EVALUATOR_MODEL, include_reason=True),
                "contextual_precision": ContextualPrecisionMetric(threshold=DEEPEVAL_THRESHOLD, model=EVALUATOR_MODEL, include_reason=True),
                "contextual_recall": ContextualRecallMetric(threshold=DEEPEVAL_THRESHOLD, model=EVALUATOR_MODEL, include_reason=True),
            }
            row = {**base, "actual_output": response.answer, "retrieval_context": json.dumps(response.contexts, ensure_ascii=False), "error": ""}
            for name, metric in metrics.items():
                outcome = metric_result(metric, test_case)
                row[f"{name}_score"] = outcome["score"]
                row[f"{name}_success"] = outcome["success"]
                row[f"{name}_reason"] = outcome["reason"]
            rows.append(row)
        except Exception as exc:
            logger.exception("DeepEval RAG call failed for record %d.", index)
            rows.append({**base, "actual_output": "", "retrieval_context": "[]", "error": str(exc)})
    return rows


def save_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DeepEval metrics against the Hybrid RAG backend.")
    parser.add_argument("--input", type=Path, default=FILTERED_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEEPEVAL_RESULTS_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        ensure_output_directories()
        rows = evaluate_records(load_records(args.input), HybridRAGAdapter())
        save_csv(rows, args.output)
        logger.info("DeepEval results saved to %s", args.output)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError) as exc:
        logger.error("DeepEval evaluation failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
