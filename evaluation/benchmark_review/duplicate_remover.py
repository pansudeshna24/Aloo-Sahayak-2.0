"""Remove near-duplicate generated questions with BGE-M3 dense embeddings."""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from evaluation.configs.config import (
    BGE_M3_MODEL_NAME,
    BGE_USE_FP16,
    DUPLICATE_REPORT_PATH,
    EMBEDDING_BATCH_SIZE,
    FILTERED_DATASET_PATH,
    RAW_DATASET_PATH,
    SIMILARITY_THRESHOLD,
    USE_BGE_M3,
    ensure_output_directories,
)

logger = logging.getLogger(__name__)


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    """Load a flat JSON benchmark dataset."""
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise ValueError("Dataset JSON must contain a list of benchmark records.")
    return data


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def normalise_question(question: str) -> str:
    """Normalise surface differences for exact-duplicate detection."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", question.lower())).strip()


class BGEEmbeddingDuplicateRemover:
    """Category-aware duplicate removal using BGE-M3 cosine similarity."""

    def __init__(
        self,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        model_name: str = BGE_M3_MODEL_NAME,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        use_fp16: bool = BGE_USE_FP16,
    ) -> None:
        if not 0 < similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be in (0, 1].")
        self.similarity_threshold = similarity_threshold
        self.model_name = model_name
        self.batch_size = batch_size
        self.use_fp16 = use_fp16
        self._model = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from FlagEmbedding import BGEM3FlagModel
            except ImportError as exc:
                raise RuntimeError(
                    "BGE-M3 requires FlagEmbedding. Install it with: pip install -U FlagEmbedding"
                ) from exc
            self._model = BGEM3FlagModel(self.model_name, use_fp16=self.use_fp16)
        return self._model

    def _embed(self, questions: Sequence[str]) -> np.ndarray:
        output = self._get_model().encode(
            list(questions),
            batch_size=self.batch_size,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        vectors = np.asarray(output["dense_vecs"], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-12, None)

    def remove_duplicates(
        self, records: Sequence[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Return retained records plus an audit report of removed records."""
        valid_positions = [
            index for index, item in enumerate(records)
            if isinstance(item.get("question"), str) and item["question"].strip()
        ]
        if not valid_positions:
            return list(records), []

        questions = [str(records[index]["question"]) for index in valid_positions]
        vectors = self._embed(questions)
        position_to_vector = dict(zip(valid_positions, vectors))

        retained: List[Dict[str, Any]] = []
        removed: List[Dict[str, Any]] = []
        retained_vectors: Dict[str, List[np.ndarray]] = {}
        retained_records: Dict[str, List[Dict[str, Any]]] = {}
        seen_exact: set[Tuple[str, str]] = set()

        for index, record in enumerate(records):
            question = str(record.get("question", "")).strip()
            category = str(record.get("category", "Unknown"))
            exact_key = (category, normalise_question(question))
            if not question:
                retained.append(record)
                continue
            if exact_key in seen_exact:
                removed.append({
                    "removed_question_id": record.get("question_id"),
                    "kept_question_id": None,
                    "reason": "exact_duplicate",
                    "similarity": 1.0,
                })
                continue

            vector = position_to_vector[index]
            category_vectors = retained_vectors.setdefault(category, [])
            category_records = retained_records.setdefault(category, [])
            if category_vectors:
                similarities = np.asarray(category_vectors) @ vector
                match_index = int(np.argmax(similarities))
                similarity = float(similarities[match_index])
                if similarity >= self.similarity_threshold:
                    removed.append({
                        "removed_question_id": record.get("question_id"),
                        "kept_question_id": category_records[match_index].get("question_id"),
                        "reason": "semantic_duplicate",
                        "similarity": round(similarity, 6),
                    })
                    continue

            seen_exact.add(exact_key)
            retained.append(record)
            category_vectors.append(vector)
            category_records.append(record)

        return retained, removed


def main() -> int:
    parser = argparse.ArgumentParser(description="Remove BGE-M3 duplicate benchmark questions.")
    parser.add_argument("--input", type=Path, default=RAW_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=FILTERED_DATASET_PATH)
    parser.add_argument("--report", type=Path, default=DUPLICATE_REPORT_PATH)
    parser.add_argument("--threshold", type=float, default=SIMILARITY_THRESHOLD)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    if not USE_BGE_M3:
        logger.error("USE_BGE_M3 is False. Enable it in evaluation/configs/config.py.")
        return 1
    try:
        ensure_output_directories()
        records = load_dataset(args.input)
        retained, removed = BGEEmbeddingDuplicateRemover(args.threshold).remove_duplicates(records)
        save_json(retained, args.output)
        save_json(removed, args.report)
        logger.info("Retained %d/%d records; removed %d duplicates.", len(retained), len(records), len(removed))
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        logger.error("Duplicate removal failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
