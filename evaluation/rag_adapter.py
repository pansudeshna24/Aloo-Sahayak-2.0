"""Configurable adapter between evaluation runners and the Hybrid RAG backend."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Tuple

from evaluation.configs.config import RAG_BACKEND_MODULE, RAG_RETRIEVE_FUNCTION


@dataclass
class RAGResponse:
    answer: str
    contexts: List[str]


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("page_content", "text", "content", "document"):
            if value.get(key) is not None:
                return str(value[key])
    for attribute in ("page_content", "text", "content"):
        if hasattr(value, attribute):
            return str(getattr(value, attribute))
    return str(value)


def _as_contexts(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Iterable):
        return [text for item in value if (text := _as_text(item).strip())]
    return [_as_text(value)]


class HybridRAGAdapter:
    """Calls the configured backend function and normalises its return value."""

    def __init__(self, module_name: str = RAG_BACKEND_MODULE, function_name: str = RAG_RETRIEVE_FUNCTION) -> None:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot import RAG backend module '{module_name}'. Set RAG_BACKEND_MODULE in config.py."
            ) from exc
        function = getattr(module, function_name, None)
        if not callable(function):
            raise RuntimeError(
                f"'{module_name}.{function_name}' is not callable. Set RAG_RETRIEVE_FUNCTION in config.py."
            )
        self._retrieve: Callable[[str], Any] = function

    def ask(self, question: str) -> RAGResponse:
        """Run the existing backend function and extract answer plus retrieved contexts.

        Supported returns: ``str``, ``(answer, contexts)``, or a dictionary with
        answer/response/result/output and contexts/context/source_documents keys.
        """
        result = self._retrieve(question)
        answer: Any = None
        contexts: Any = None
        if isinstance(result, tuple) and len(result) == 2:
            answer, contexts = result
        elif isinstance(result, dict):
            answer = next((result[key] for key in ("answer", "response", "result", "output", "generated_answer") if key in result), None)
            contexts = next((result[key] for key in ("contexts", "retrieval_context", "retrieved_contexts", "source_documents", "documents") if key in result), None)
        elif isinstance(result, str):
            answer = result
        else:
            answer = getattr(result, "answer", getattr(result, "response", None))
            contexts = getattr(result, "contexts", getattr(result, "source_documents", None))

        answer_text = _as_text(answer).strip() if answer is not None else ""
        context_texts = _as_contexts(contexts)
        if not answer_text:
            raise RuntimeError("The configured RAG function did not return an answer string.")
        if not context_texts:
            raise RuntimeError("The configured RAG function did not return retrieved contexts.")
        return RAGResponse(answer=answer_text, contexts=context_texts)
