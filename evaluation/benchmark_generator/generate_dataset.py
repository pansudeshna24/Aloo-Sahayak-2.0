"""CLI entry point for creating a raw benchmark dataset from chunk records.

Run from the repository root:
    python evaluation/benchmark_generator/generate_dataset.py
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.benchmark_generator.llm_generator import BenchmarkLLMGenerator
from evaluation.configs.config import (
    CHUNKS_PATH,
    MAX_RETRIES,
    OPENAI_MODEL,
    OPENAI_TEMPERATURE,
    RAW_DATASET_PATH,
    ensure_output_directories,
)


logger = logging.getLogger(__name__)
DEFAULT_CHUNKS_PATH = CHUNKS_PATH
DEFAULT_OUTPUT_PATH = RAW_DATASET_PATH


def load_chunks(path: Path) -> List[Dict[str, Any]]:
    """Load and validate the list of chunk dictionaries from a pickle file."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Chunks file was not found: {path}. Use --chunks to provide its location."
        )

    with path.open("rb") as file:
        loaded = pickle.load(file)

    if not isinstance(loaded, list):
        raise TypeError("chunks.pkl must contain a list of dictionaries.")

    chunks: List[Dict[str, Any]] = []
    for index, chunk in enumerate(loaded):
        if not isinstance(chunk, dict):
            logger.warning("Skipping item %d: expected a dictionary, got %s.", index, type(chunk).__name__)
            continue
        if not str(chunk.get("text", "")).strip():
            logger.warning("Skipping item %d: empty 'text' field.", index)
            continue
        normalized = dict(chunk)
        normalized.setdefault("chunk_id", index)
        normalized.setdefault("source", "Unknown")
        chunks.append(normalized)

    if not chunks:
        raise ValueError("No valid chunks were found in the input file.")
    return chunks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a raw RAG benchmark dataset.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH, help="Path to chunks.pkl.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Destination JSON path.")
    parser.add_argument("--model", default=OPENAI_MODEL, help="OpenAI model name.")
    parser.add_argument("--temperature", type=float, default=OPENAI_TEMPERATURE, help="Sampling temperature.")
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES, help="Retries per failed chunk.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N valid chunks.")
    return parser


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_parser().parse_args()

    try:
        ensure_output_directories()
        chunks = load_chunks(args.chunks)
        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("--limit must be at least 1.")
            chunks = chunks[: args.limit]

        logger.info("Loaded %d valid chunks from %s", len(chunks), args.chunks)
        generator = BenchmarkLLMGenerator(
            model=args.model,
            temperature=args.temperature,
            max_retries=args.max_retries,
        )
        dataset = generator.generate_dataset(chunks)
        generator.save_json(dataset, args.output)
        generator.print_statistics(dataset)
        logger.info("Raw benchmark dataset written to %s", args.output)
        return 0
    except (FileNotFoundError, TypeError, ValueError, pickle.UnpicklingError) as exc:
        logger.error("Dataset generation failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
