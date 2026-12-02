"""Generate grounded potato-disease RAG benchmark questions from document chunks."""

from __future__ import annotations

import json
import logging
import random
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from openai import OpenAI

from evaluation.configs.config import (
    BASE_RETRY_DELAY,
    MAX_RETRIES,
    MAX_RETRY_DELAY,
    OPENAI_MODEL,
    OPENAI_TEMPERATURE,
    QUESTION_TYPES,
    QUESTIONS_PER_CHUNK,
    REQUEST_TIMEOUT,
    VALID_DIFFICULTY,
)
from evaluation.prompts.benchmark_prompts import MASTER_PROMPT, SYSTEM_PROMPT


logger = logging.getLogger(__name__)

QUESTION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "question": {"type": "string"},
                    "ground_truth": {"type": "string"},
                    "reference_context": {"type": "string"},
                    "category": {"type": "string", "enum": QUESTION_TYPES},
                    "difficulty": {"type": "string", "enum": VALID_DIFFICULTY},
                    "expected_answer_type": {"type": "string"},
                },
                "required": [
                    "question", "ground_truth", "reference_context", "category",
                    "difficulty", "expected_answer_type",
                ],
            },
        }
    },
    "required": ["questions"],
}


class BenchmarkLLMGenerator:
    """Generate a flat, metadata-enriched dataset from text chunks."""

    def __init__(
        self,
        model: str = OPENAI_MODEL,
        temperature: float = OPENAI_TEMPERATURE,
        max_retries: int = MAX_RETRIES,
        base_retry_delay: float = BASE_RETRY_DELAY,
        max_retry_delay: float = MAX_RETRY_DELAY,
        client: Optional[OpenAI] = None,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1.")
        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2.")
        self.client = client or OpenAI(timeout=REQUEST_TIMEOUT)
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.base_retry_delay = base_retry_delay
        self.max_retry_delay = max_retry_delay

    @staticmethod
    def parse_json(response_text: Optional[str]) -> Optional[Dict[str, Any]]:
        """Parse model output, accepting only a JSON object."""
        if not response_text or not response_text.strip():
            return None
        try:
            parsed = json.loads(response_text)
        except json.JSONDecodeError:
            logger.exception("Model output was not valid JSON.")
            return None
        if not isinstance(parsed, dict):
            logger.error("Model output must be a JSON object.")
            return None
        return parsed

    @staticmethod
    def _valid_question(item: Any) -> bool:
        required = (
            "question", "ground_truth", "reference_context", "category",
            "difficulty", "expected_answer_type",
        )
        return (
            isinstance(item, dict)
            and all(isinstance(item.get(key), str) and item[key].strip() for key in required)
            and item["category"] in QUESTION_TYPES
            and item["difficulty"] in VALID_DIFFICULTY
        )

    def _validate_response(self, data: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
        questions = data.get("questions")
        if not isinstance(questions, list) or not questions:
            logger.error("Response must contain a non-empty 'questions' list.")
            return None
        if len(questions) != QUESTIONS_PER_CHUNK:
            logger.error(
                "Response must contain exactly %d questions; received %d.",
                QUESTIONS_PER_CHUNK,
                len(questions),
            )
            return None
        if not all(self._valid_question(item) for item in questions):
            logger.error("Response contains an invalid question record.")
            return None
        return questions

    def generate_from_chunk(self, chunk: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        """Generate five question records from one chunk; does not retry."""
        context = str(chunk.get("text", "")).strip()
        if not context:
            logger.warning("Received an empty chunk.")
            return None
        source = str(chunk.get("source", chunk.get("source_pdf", "Unknown")))
        logger.info("Generating benchmark questions for: %s", source)
        try:
            response = self.client.responses.create(
                model=self.model,
                instructions=SYSTEM_PROMPT,
                input=MASTER_PROMPT.format(context=context),
                temperature=self.temperature,
                text={"format": {
                    "type": "json_schema", "name": "benchmark_questions",
                    "strict": True, "schema": QUESTION_SCHEMA,
                }},
            )
            response_text = response.output_text
        except Exception as exc:
            logger.warning("OpenAI request failed: %s", exc)
            return None

        data = self.parse_json(response_text)
        if data is None:
            return None
        questions = self._validate_response(data)
        if questions is None:
            return None

        records: List[Dict[str, Any]] = []
        for item in questions:
            records.append({
                "question_id": str(uuid.uuid4()),
                "question": item["question"].strip(),
                "ground_truth": item["ground_truth"].strip(),
                "reference_context": item["reference_context"].strip(),
                "category": item["category"].strip(),
                "difficulty": item["difficulty"],
                "expected_answer_type": item["expected_answer_type"].strip(),
                "source_pdf": source,
                "chunk_length": len(context),
                "chunk_id": chunk.get("chunk_id"),
                "generated_model": self.model,
            })
        logger.info("Generated %d benchmark questions.", len(records))
        return records

    def generate_with_retry(self, chunk: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        """Generate one chunk with exponential-backoff retries and jitter."""
        for attempt in range(1, self.max_retries + 1):
            logger.info("Generation attempt %d/%d", attempt, self.max_retries)
            result = self.generate_from_chunk(chunk)
            if result is not None:
                return result
            if attempt < self.max_retries:
                delay = min(self.max_retry_delay, self.base_retry_delay * (2 ** (attempt - 1)))
                delay += random.uniform(0, min(1.0, delay * 0.1))
                logger.warning("Retrying failed chunk in %.1f seconds.", delay)
                time.sleep(delay)
        logger.error("Maximum retry limit reached; skipping chunk.")
        return None

    def generate_dataset(self, chunks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate one flat list of records from every input chunk."""
        dataset: List[Dict[str, Any]] = []
        total = len(chunks)
        for index, chunk in enumerate(chunks, start=1):
            logger.info("[%d/%d] Processing chunk.", index, total)
            generated = self.generate_with_retry(chunk)
            if generated:
                dataset.extend(generated)
                logger.info("Current dataset size: %d", len(dataset))
        logger.info("Generation completed. Total questions: %d", len(dataset))
        return dataset

    @staticmethod
    def print_statistics(dataset: Sequence[Dict[str, Any]]) -> None:
        """Print category and difficulty distributions."""
        categories = Counter(str(item.get("category", "Unknown")) for item in dataset)
        difficulties = Counter(str(item.get("difficulty", "Unknown")) for item in dataset)
        print("\n" + "=" * 80)
        print("BENCHMARK DATASET SUMMARY\n" + "=" * 80)
        print(f"Total Questions : {len(dataset)}\n\nCategory Distribution\n")
        for name, count in sorted(categories.items()):
            print(f"{name:<35} {count}")
        print("\nDifficulty Distribution\n")
        for name, count in sorted(difficulties.items()):
            print(f"{name:<20} {count}")
        print("=" * 80)

    @staticmethod
    def save_json(dataset: Sequence[Dict[str, Any]], output_path: Union[str, Path]) -> None:
        """Save the flat dataset as UTF-8 JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(list(dataset), file, indent=2, ensure_ascii=False)
        logger.info("Dataset saved: %s", path)
