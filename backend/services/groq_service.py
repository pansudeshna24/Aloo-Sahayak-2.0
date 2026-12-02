"""
Groq LLM service for Aloo Sahayak 2.0.

GPT-OSS can spend a substantial part of its token budget on reasoning.
A 700-token output cap can therefore end with finish_reason="length"
before any user-facing answer is returned.

This service retries truncated/empty generations once with a larger
completion budget. It never returns hidden reasoning as the answer.
"""
from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0.2"))
TIMEOUT = int(os.getenv("GROQ_TIMEOUT", "90"))
MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "2"))

# First attempt is deliberately larger than the previous 700-token cap.
INITIAL_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "2048"))
RETRY_MAX_TOKENS = int(os.getenv("GROQ_RETRY_MAX_TOKENS", "4096"))


def _build_llm(max_tokens: int) -> ChatGroq:
    """Create a non-streaming Groq client for the requested output budget."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to the backend .env file."
        )

    return ChatGroq(
        model=MODEL_NAME,
        groq_api_key=api_key,
        temperature=TEMPERATURE,
        max_tokens=max_tokens,
        timeout=TIMEOUT,
        max_retries=MAX_RETRIES,
        streaming=False,
    )


def _extract_content(response: Any) -> str:
    """Extract only user-facing text from a LangChain response."""
    if response is None:
        return ""

    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                # Do not expose reasoning or non-text blocks.
                block_type = str(block.get("type", "text")).casefold()
                if block_type in {"text", "output_text"} and block.get("text"):
                    parts.append(str(block["text"]))
        return "\n".join(part.strip() for part in parts if part.strip()).strip()

    return str(content).strip() if content is not None else ""


def _finish_reason(response: Any) -> str:
    """Read finish_reason across common LangChain metadata layouts."""
    metadata = getattr(response, "response_metadata", None) or {}
    if isinstance(metadata, dict):
        reason = metadata.get("finish_reason")
        if reason:
            return str(reason).casefold()

    additional = getattr(response, "additional_kwargs", None) or {}
    if isinstance(additional, dict):
        reason = additional.get("finish_reason")
        if reason:
            return str(reason).casefold()

    return ""


def generate_answer(prompt: str) -> str:
    """
    Generate a grounded answer.

    If the model hits its output limit or returns no visible text, retry once
    with a larger token allowance. Raise a clear exception if still unusable;
    the RAG service decides how to report an unavailable explanation.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Cannot generate an answer from an empty prompt.")

    attempts = (
        (INITIAL_MAX_TOKENS, "initial"),
        (max(RETRY_MAX_TOKENS, INITIAL_MAX_TOKENS + 512), "retry"),
    )
    last_reason = ""
    last_error = None

    for token_limit, attempt_name in attempts:
        try:
            print(
                f"[Groq] model={MODEL_NAME} attempt={attempt_name} "
                f"max_tokens={token_limit} prompt_chars={len(prompt)}"
            )
            response = _build_llm(token_limit).invoke(prompt)
            content = _extract_content(response)
            reason = _finish_reason(response)
            last_reason = reason

            print(
                f"[Groq] attempt={attempt_name} finish_reason={reason or 'unknown'} "
                f"content_chars={len(content)}"
            )

            # A length finish means the answer may have been cut off.
            # Retry even if there is partial text; do not silently return it.
            if reason in {"length", "max_tokens"}:
                continue

            if content:
                return content

            # Empty output is retried with the larger budget.
            continue

        except Exception as exc:
            last_error = exc
            print(
                f"[Groq] {attempt_name} generation failed: "
                f"{type(exc).__name__}: {exc}"
            )
            # Retry transient/provider failures once using the larger budget.
            continue

    detail = (
        f" Last finish_reason={last_reason}." if last_reason else ""
    )
    if last_error:
        detail += f" Last error={type(last_error).__name__}: {last_error}"

    raise RuntimeError(
        f"Groq model '{MODEL_NAME}' did not return a complete text answer "
        f"after two attempts.{detail}"
    )
