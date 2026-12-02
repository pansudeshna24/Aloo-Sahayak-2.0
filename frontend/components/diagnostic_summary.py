
"""
=========================================================
Aloo Sahayak 2.0
Diagnostic Summary Component
=========================================================

Displays:
- Crop and field details.
- Symptom answers.
- Diagnostic image.
- CNN prediction, when available.
- Dynamic CoT result, when available.
- CNN and CoT reconciliation, when available.

CNN and Dynamic CoT results are displayed independently.
This component does not select an automatic final winner.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from typing import Any

import streamlit as st

from components.image_preview import render_image_preview
from utils.session import (
    get_crop_details,
    get_diagnostic_answers,
    get_uploaded_image,
)


# =========================================================
# Formatting Helpers
# =========================================================

def _format_label(key: str) -> str:
    """Convert a data key into a readable label."""

    return (
        str(key)
        .replace("_", " ")
        .replace("-", " ")
        .strip()
        .title()
    )


def _format_value(value: Any) -> str:
    """Convert a diagnostic value into displayable text."""

    if value is None or value == "":
        return "Not provided"

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, (list, tuple, set)):
        if not value:
            return "None"

        return ", ".join(
            _format_value(item)
            for item in value
        )

    if isinstance(value, dict):
        if not value:
            return "Not provided"

        return "\n".join(
            f"{_format_label(str(key))}: {_format_value(item)}"
            for key, item in value.items()
        )

    return str(value)


def _build_question_labels(
    questions: list[dict[str, Any]] | None,
) -> dict[str, str]:
    """Build a mapping between question IDs and readable labels."""

    labels = {}

    for index, question in enumerate(
        questions or [],
        start=1,
    ):
        if not isinstance(question, dict):
            continue

        question_id = str(
            question.get("id")
            or question.get("question_id")
            or question.get("key")
            or question.get("code")
            or f"question_{index}"
        )

        question_text = str(
            question.get("question")
            or question.get("question_text")
            or question.get("text")
            or question.get("label")
            or _format_label(question_id)
        )

        labels[question_id] = question_text

    return labels


def _render_key_value(
    label: str,
    value: Any,
) -> None:
    """Render one formatted key-value pair."""

    st.markdown(f"**{label}**")
    st.write(_format_value(value))


def _get_first_available(
    data: dict[str, Any],
    keys: tuple[str, ...],
    default: Any = None,
) -> Any:
    """Return the first non-empty value from supported keys."""

    for key in keys:
        value = data.get(key)

        if value is not None and value != "":
            return value

    return default


# =========================================================
# Crop Details Summary
# =========================================================

def render_crop_details_summary(
    crop_details: dict[str, Any],
) -> None:
    """Render saved crop and field details."""

    st.markdown("### 🌱 Crop Details")

    if not crop_details:
        st.info("No crop details are available.")
        return

    if not isinstance(crop_details, dict):
        st.warning("Crop details are not in the expected format.")
        return

    for key, value in crop_details.items():
        _render_key_value(
            _format_label(str(key)),
            value,
        )


# =========================================================
# Answers Summary
# =========================================================

def render_answers_summary(
    answers: dict[str, Any],
    *,
    questions: list[dict[str, Any]] | None = None,
) -> None:
    """Render saved diagnostic answers with readable questions."""

    st.markdown("### 📋 Symptom Answers")

    if not answers:
        st.info("No symptom answers are available.")
        return

    if not isinstance(answers, dict):
        st.warning("Symptom answers are not in the expected format.")
        return

    question_labels = _build_question_labels(questions)

    for question_id, answer in answers.items():

        label = question_labels.get(
            str(question_id),
            _format_label(str(question_id)),
        )

        st.markdown(f"**{label}**")
        st.write(_format_value(answer))


# =========================================================
# Image Summary
# =========================================================

def render_diagnostic_image(
    image: Any,
    *,
    key: str,
) -> None:
    """Render the image included in the diagnosis."""

    st.markdown("### 📷 Diagnostic Image")

    if image is None:
        st.info(
            "No diagnostic image is available. "
            "Image upload is optional."
        )
        return

    try:
        render_image_preview(
            image,
            key=key,
            caption="Crop image selected for diagnosis",
            show_details=True,
            allow_remove=False,
        )

    except Exception as exc:
        st.warning(
            f"The diagnostic image could not be displayed: {exc}"
        )


# =========================================================
# CNN Result Summary
# =========================================================

def render_cnn_result_summary(
    cnn_result: dict[str, Any] | None,
) -> None:
    """Display the independent CNN classification result."""

    st.markdown("### 🧠 CNN Image Classification")

    if not cnn_result:
        st.info(
            "CNN image classification is not available "
            "for this diagnostic session."
        )
        return

    if not isinstance(cnn_result, dict):
        st.warning("CNN result is not in the expected format.")
        return

    prediction = _get_first_available(
        cnn_result,
        (
            "predicted_class",
            "prediction",
            "class_name",
            "disease",
            "label",
            "predicted_label",
        ),
    )

    confidence = _get_first_available(
        cnn_result,
        (
            "confidence",
            "confidence_score",
            "probability",
            "score",
        ),
    )

    if prediction is not None:
        st.markdown(f"**Predicted class:** {_format_value(prediction)}")

    if confidence is not None:
        st.markdown(
            f"**CNN confidence score:** {_format_value(confidence)}"
        )

    st.caption(
        "The CNN score is a model confidence output and should not "
        "be interpreted as a calibrated probability unless the "
        "model has been calibrated and validated."
    )

    details = {
        key: value
        for key, value in cnn_result.items()
        if key not in {
            "predicted_class",
            "prediction",
            "class_name",
            "disease",
            "label",
            "predicted_label",
            "confidence",
            "confidence_score",
            "probability",
            "score",
        }
    }

    if details:
        with st.expander("Additional CNN Details"):
            for key, value in details.items():
                _render_key_value(
                    _format_label(str(key)),
                    value,
                )


# =========================================================
# Dynamic CoT Result Summary
# =========================================================

def render_cot_result_summary(
    cot_result: dict[str, Any] | None,
) -> None:
    """Display the independent Dynamic CoT diagnosis result."""

    st.markdown("### 🔍 Dynamic CoT Diagnosis")

    if not cot_result:
        st.info(
            "Dynamic CoT diagnosis is not available "
            "for this diagnostic session."
        )
        return

    if not isinstance(cot_result, dict):
        st.warning("Dynamic CoT result is not in the expected format.")
        return

    diagnosis = _get_first_available(
        cot_result,
        (
            "diagnosis",
            "predicted_disease",
            "possible_disease",
            "disease",
            "final_diagnosis",
            "result",
        ),
    )

    route = _get_first_available(
        cot_result,
        (
            "route",
            "selected_route",
            "route_id",
        ),
    )

    evidence_support = _get_first_available(
        cot_result,
        (
            "evidence_support",
            "symptom_evidence_support",
            "support_score",
        ),
    )

    if route is not None:
        _render_key_value(
            "Selected diagnostic route",
            route,
        )

    if diagnosis is not None:
        _render_key_value(
            "Possible diagnosis",
            diagnosis,
        )

    if evidence_support is not None:
        _render_key_value(
            "Symptom evidence support",
            evidence_support,
        )

    status = _get_first_available(
        cot_result,
        (
            "status",
            "diagnosis_status",
            "confirmation_status",
        ),
    )

    if status is not None:
        _render_key_value(
            "Diagnostic status",
            status,
        )

    details = {
        key: value
        for key, value in cot_result.items()
        if key not in {
            "diagnosis",
            "predicted_disease",
            "possible_disease",
            "disease",
            "final_diagnosis",
            "result",
            "route",
            "selected_route",
            "route_id",
            "evidence_support",
            "symptom_evidence_support",
            "support_score",
            "status",
            "diagnosis_status",
            "confirmation_status",
        }
    }

    if details:
        with st.expander("Additional Dynamic CoT Details"):
            for key, value in details.items():
                _render_key_value(
                    _format_label(str(key)),
                    value,
                )


# =========================================================
# CNN + CoT Reconciliation Summary
# =========================================================

def render_reconciliation_summary(
    reconciliation_result: dict[str, Any] | None,
) -> None:
    """
    Display the CNN and Dynamic CoT reconciliation result.

    Does not automatically select a diagnosis when the
    two diagnostic methods disagree.
    """

    st.markdown("### 🔄 CNN + Dynamic CoT Reconciliation")

    if not reconciliation_result:
        st.info(
            "Reconciliation has not been performed yet."
        )
        return

    if not isinstance(reconciliation_result, dict):
        st.warning(
            "Reconciliation result is not in the expected format."
        )
        return

    status = _get_first_available(
        reconciliation_result,
        (
            "status",
            "reconciliation_status",
            "agreement_status",
        ),
    )

    explanation = _get_first_available(
        reconciliation_result,
        (
            "explanation",
            "message",
            "reason",
            "summary",
        ),
    )

    final_candidate = _get_first_available(
        reconciliation_result,
        (
            "final_candidate",
            "final_diagnosis",
            "selected_diagnosis",
        ),
    )

    follow_up_required = _get_first_available(
        reconciliation_result,
        (
            "follow_up_required",
            "requires_follow_up",
            "needs_follow_up",
        ),
    )

    if status is not None:
        st.markdown(f"**Reconciliation status:** {_format_value(status)}")

    if explanation is not None:
        st.info(_format_value(explanation))

    if final_candidate is not None:
        st.markdown(
            f"**Final candidate:** {_format_value(final_candidate)}"
        )
    else:
        st.warning(
            "No final diagnosis has been selected by the "
            "reconciliation process."
        )

    if follow_up_required is not None:
        if isinstance(follow_up_required, bool):
            if follow_up_required:
                st.warning("Additional diagnostic follow-up is required.")
            else:
                st.success("No additional follow-up is currently indicated.")
        else:
            _render_key_value(
                "Follow-up required",
                follow_up_required,
            )

    if str(status).upper() == "DISAGREEMENT":
        st.warning(
            "CNN and Dynamic CoT have produced different diagnostic "
            "results. Neither result has been automatically selected "
            "as the winner. Review the symptoms and obtain additional "
            "evidence before making a management decision."
        )

    with st.expander("Full Reconciliation Details"):
        for key, value in reconciliation_result.items():
            _render_key_value(
                _format_label(str(key)),
                value,
            )


# =========================================================
# Complete Diagnostic Summary
# =========================================================

def render_diagnostic_summary(
    *,
    crop_details: dict[str, Any] | None = None,
    answers: dict[str, Any] | None = None,
    image: Any = None,
    questions: list[dict[str, Any]] | None = None,
    title: str = "Diagnostic Summary",
    key: str = "diagnostic_summary",
    expanded: bool = True,
    cnn_result: dict[str, Any] | None = None,
    cot_result: dict[str, Any] | None = None,
    reconciliation_result: dict[str, Any] | None = None,
) -> None:
    """
    Render the complete diagnostic-information summary.

    When crop details, answers or image are omitted,
    saved session values are obtained through the
    existing session manager.

    CNN, CoT and reconciliation results are optional.
    They should be passed explicitly when available.
    """

    selected_crop_details = (
        crop_details
        if crop_details is not None
        else get_crop_details()
    )

    selected_answers = (
        answers
        if answers is not None
        else get_diagnostic_answers()
    )

    selected_image = (
        image
        if image is not None
        else get_uploaded_image()
    )

    selected_crop_details = selected_crop_details or {}
    selected_answers = selected_answers or {}

    with st.container(border=True):

        st.markdown(f"## 📝 {title}")

        # -------------------------------------------------
        # Crop and image information
        # -------------------------------------------------

        with st.expander(
            "🌱 Crop and Image Information",
            expanded=expanded,
        ):

            details_column, image_column = st.columns(
                [1, 1],
                gap="large",
            )

            with details_column:
                render_crop_details_summary(
                    selected_crop_details
                )

            with image_column:
                render_diagnostic_image(
                    selected_image,
                    key=f"{key}_image",
                )

        # -------------------------------------------------
        # Symptom information
        # -------------------------------------------------

        with st.expander(
            "📋 Symptom Information",
            expanded=expanded,
        ):
            render_answers_summary(
                selected_answers,
                questions=questions,
            )

        # -------------------------------------------------
        # CNN result
        # -------------------------------------------------

        if cnn_result is not None:
            with st.expander(
                "🧠 CNN Classification Result",
                expanded=expanded,
            ):
                render_cnn_result_summary(cnn_result)

        # -------------------------------------------------
        # Dynamic CoT result
        # -------------------------------------------------

        if cot_result is not None:
            with st.expander(
                "🔍 Dynamic CoT Result",
                expanded=expanded,
            ):
                render_cot_result_summary(cot_result)

        # -------------------------------------------------
        # Reconciliation result
        # -------------------------------------------------

        if reconciliation_result is not None:
            with st.expander(
                "🔄 Reconciliation Result",
                expanded=True,
            ):
                render_reconciliation_summary(
                    reconciliation_result
                )
