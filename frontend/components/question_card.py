
"""
=========================================================
Aloo Sahayak 2.0
Diagnostic Question Card
=========================================================

Renders reusable symptom questions for the guided
Diagnostic Mode workflow.

Supports:
- Single-choice questions.
- Multiple-choice questions.
- Yes / No questions.
- Text responses.
- Numeric responses.
- Dynamically generated question dictionaries.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from typing import Any

import streamlit as st

from utils.helpers import notify
from utils.session import (
    get_diagnostic_answers,
    save_answer,
)


# =========================================================
# Question Helpers
# =========================================================

def _get_question_id(
    question: dict[str, Any],
    index: int,
) -> str:
    """Return a stable identifier for a question."""

    question_id = (
        question.get("id")
        or question.get("question_id")
        or question.get("key")
        or question.get("code")
        or f"question_{index}"
    )

    return str(question_id)


def _get_question_text(
    question: dict[str, Any],
) -> str:
    """Return the display text of a question."""

    text = (
        question.get("question")
        or question.get("question_text")
        or question.get("text")
        or question.get("label")
        or question.get("prompt")
        or "Diagnostic question"
    )

    return str(text)


def _get_question_type(
    question: dict[str, Any],
) -> str:
    """Return a normalized question type."""

    raw_type = (
        question.get("type")
        or question.get("question_type")
        or question.get("input_type")
        or question.get("answer_type")
        or "single_choice"
    )

    question_type = str(raw_type).strip().lower().replace("-", "_").replace(" ", "_")

    aliases = {
        "radio": "single_choice",
        "select": "single_choice",
        "choice": "single_choice",
        "single": "single_choice",
        "single_select": "single_choice",
        "boolean": "yes_no",
        "bool": "yes_no",
        "yes/no": "yes_no",
        "yes_no_not_sure": "yes_no",
        "checkbox": "multiple_choice",
        "multiselect": "multiple_choice",
        "multi_select": "multiple_choice",
        "multiple": "multiple_choice",
        "textarea": "text",
        "string": "text",
        "free_text": "text",
        "integer": "number",
        "float": "number",
        "numeric": "number",
    }

    return aliases.get(question_type, question_type)


def _get_question_options(
    question: dict[str, Any],
) -> list[Any]:
    """Extract answer options from supported question fields."""

    options = (
        question.get("options")
        or question.get("choices")
        or question.get("answer_options")
        or question.get("responses")
        or []
    )

    if not isinstance(options, (list, tuple)):
        return []

    return list(options)


def _get_option_value(option: Any) -> Any:
    """Extract the stored value from an option dictionary."""

    if isinstance(option, dict):
        return (
            option.get("value")
            if "value" in option
            else option.get("label", str(option))
        )

    return option


def _get_option_label(option: Any) -> str:
    """Extract the human-readable label from an option."""

    if isinstance(option, dict):
        return str(
            option.get("label")
            or option.get("text")
            or option.get("value")
            or option
        )

    return str(option)


def _is_answer_empty(answer: Any) -> bool:
    """Return whether an answer should be treated as empty."""

    if answer is None:
        return True

    if isinstance(answer, str):
        return not answer.strip()

    if isinstance(answer, (list, tuple, set, dict)):
        return len(answer) == 0

    return False


# =========================================================
# Input Renderers
# =========================================================

def _render_single_choice(
    question_text: str,
    options: list[Any],
    saved_answer: Any,
    widget_key: str,
) -> Any:
    """Render a single-choice question."""

    option_values = [
        _get_option_value(option)
        for option in options
    ]

    option_labels = {
        _get_option_value(option): _get_option_label(option)
        for option in options
    }

    saved_index = None

    if saved_answer in option_values:
        saved_index = option_values.index(saved_answer)

    selected = st.radio(
        question_text,
        options=option_values,
        index=saved_index,
        format_func=lambda value: option_labels.get(
            value,
            str(value),
        ),
        key=widget_key,
    )

    return selected


def _render_multiple_choice(
    question_text: str,
    options: list[Any],
    saved_answer: Any,
    widget_key: str,
) -> list[Any]:
    """Render a multiple-choice question."""

    option_values = [
        _get_option_value(option)
        for option in options
    ]

    option_labels = {
        _get_option_value(option): _get_option_label(option)
        for option in options
    }

    saved_values = (
        list(saved_answer)
        if isinstance(saved_answer, (list, tuple, set))
        else []
    )

    default_values = [
        value
        for value in saved_values
        if value in option_values
    ]

    return st.multiselect(
        question_text,
        options=option_values,
        default=default_values,
        format_func=lambda value: option_labels.get(
            value,
            str(value),
        ),
        key=widget_key,
    )


def _render_yes_no(
    question_text: str,
    saved_answer: Any,
    widget_key: str,
    question: dict[str, Any],
) -> Any:
    """Render a Yes/No/Not Sure question."""

    options = question.get(
        "options",
        ["Yes", "No", "Not Sure", "Not Observable"],
    )

    if not isinstance(options, (list, tuple)) or not options:
        options = ["Yes", "No", "Not Sure", "Not Observable"]

    options = list(options)

    option_values = [
        _get_option_value(option)
        for option in options
    ]

    option_labels = {
        _get_option_value(option): _get_option_label(option)
        for option in options
    }

    saved_index = None

    if saved_answer in option_values:
        saved_index = option_values.index(saved_answer)

    return st.radio(
        question_text,
        options=option_values,
        index=saved_index,
        horizontal=True,
        format_func=lambda value: option_labels.get(
            value,
            str(value),
        ),
        key=widget_key,
    )


def _render_text(
    question_text: str,
    saved_answer: Any,
    widget_key: str,
    placeholder: str,
) -> str:
    """Render a free-text question."""

    return st.text_area(
        question_text,
        value=str(saved_answer or ""),
        placeholder=placeholder,
        height=100,
        max_chars=1000,
        key=widget_key,
    )


def _render_number(
    question_text: str,
    saved_answer: Any,
    widget_key: str,
    question: dict[str, Any],
) -> float:
    """Render a numeric question."""

    minimum = question.get(
        "min_value",
        question.get("min", 0.0),
    )

    maximum = question.get(
        "max_value",
        question.get("max", 1000.0),
    )

    step = question.get("step", 1.0)

    try:
        minimum = float(minimum)
        maximum = float(maximum)
        step = float(step)

        if minimum > maximum:
            minimum, maximum = maximum, minimum

        if step <= 0:
            step = 1.0

    except (TypeError, ValueError):
        minimum = 0.0
        maximum = 1000.0
        step = 1.0

    try:
        default_value = float(saved_answer)
    except (TypeError, ValueError):
        default_value = minimum

    default_value = max(
        minimum,
        min(default_value, maximum),
    )

    return st.number_input(
        question_text,
        min_value=minimum,
        max_value=maximum,
        value=default_value,
        step=step,
        key=widget_key,
    )


# =========================================================
# Question Input Dispatcher
# =========================================================

def _render_question_input(
    question: dict[str, Any],
    question_text: str,
    question_type: str,
    saved_answer: Any,
    widget_key: str,
) -> Any:
    """Render the input matching the question type."""

    options = _get_question_options(question)

    if question_type == "single_choice":
        if not options:
            st.warning(
                "No answer options are configured for this question."
            )
            return None

        return _render_single_choice(
            question_text,
            options,
            saved_answer,
            widget_key,
        )

    if question_type == "multiple_choice":
        if not options:
            st.warning(
                "No answer options are configured for this question."
            )
            return None

        return _render_multiple_choice(
            question_text,
            options,
            saved_answer,
            widget_key,
        )

    if question_type == "yes_no":
        return _render_yes_no(
            question_text,
            saved_answer,
            widget_key,
            question,
        )

    if question_type == "text":
        return _render_text(
            question_text,
            saved_answer,
            widget_key,
            str(
                question.get("placeholder")
                or question.get("help")
                or "Describe what you observed..."
            ),
        )

    if question_type == "number":
        return _render_number(
            question_text,
            saved_answer,
            widget_key,
            question,
        )

    st.error(
        f"Unsupported question type: {question_type}"
    )

    return None


# =========================================================
# Question Card
# =========================================================

def render_question_card(
    question: dict[str, Any],
    *,
    index: int,
    total: int | None = None,
    key: str = "diagnostic",
) -> Any:
    """
    Render one diagnostic question and save its answer.

    Args:
        question:
            Question dictionary.

        index:
            Question number. Use a consistent index for
            the same question during reruns.

        total:
            Optional total number of questions.

        key:
            Prefix used to create unique Streamlit widget keys.

    Returns:
        Saved answer or newly submitted answer.
    """

    if not isinstance(question, dict):
        st.error("Invalid diagnostic question format.")
        return None

    question_id = _get_question_id(
        question,
        index,
    )

    question_text = _get_question_text(question)
    question_type = _get_question_type(question)

    answers = get_diagnostic_answers() or {}

    saved_answer = answers.get(question_id)

    progress_text = (
        f"Question {index} of {total}"
        if total is not None
        else f"Question {index}"
    )

    widget_key = f"{key}_{question_id}_input"
    button_key = f"{key}_{question_id}_save"

    with st.container(border=True):

        st.caption(progress_text)

        category = (
            question.get("category")
            or question.get("disease")
            or question.get("route")
        )

        if category:
            st.caption(f"Category: {category}")

        help_text = (
            question.get("help")
            or question.get("help_text")
            or question.get("description")
        )

        if help_text:
            st.info(str(help_text))

        answer = _render_question_input(
            question=question,
            question_text=question_text,
            question_type=question_type,
            saved_answer=saved_answer,
            widget_key=widget_key,
        )

        submitted = st.button(
            "Save Answer",
            type="primary",
            use_container_width=True,
            key=button_key,
        )

    if not submitted:
        return saved_answer

    required = question.get("required", True)

    if required and _is_answer_empty(answer):
        notify(
            "Please answer this question before continuing.",
            "warning",
        )
        return saved_answer

    if answer is None and not required:
        # Do not overwrite an existing answer with None.
        return saved_answer

    try:
        save_answer(
            question_id,
            answer,
        )

        notify(
            "Answer saved successfully.",
            "success",
        )

        return answer

    except Exception as exc:
        st.error(
            f"Unable to save the answer: {exc}"
        )
        return saved_answer
