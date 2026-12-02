
"""
Aloo Sahayak 2.0
CNN and Dynamic CoT Reconciliation Card

Displays comparison information only.
It never changes either model result or automatically chooses a winner.

CNN model scores and Dynamic CoT symptom-evidence support are
different measures and must not be compared numerically.
"""

from __future__ import annotations

from typing import Any, Optional

import streamlit as st

from utils.i18n import t


def _ui(key: str, default: str) -> str:
    """Translate fixed UI text with a safe English fallback."""
    try:
        translated = t(key, default=default)
        return str(translated) if translated not in (None, "") else default
    except Exception:
        return default


def _first_value(
    data: Any,
    keys: tuple[str, ...],
    default: Any = None,
) -> Any:
    """Return the first non-empty value from a dictionary."""
    if not isinstance(data, dict):
        return default

    for key in keys:
        value = data.get(key)

        if value is None or value == "":
            continue

        if isinstance(value, (dict, list)) and not value:
            continue

        return value

    return default


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _cnn_payload(
    cnn_result: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """
    Extract only explicit CNN data.

    Supported structures:
      1. {"cnn": {...}}
      2. {"cnn_result": {...}}
      3. {"cnn_prediction": ..., "cnn_confidence": ...}
      4. A direct CNN-only result dictionary.

    Generic top-level prediction is not accepted when the response
    contains CLIP/RAG data, because it may refer to another model.
    """
    if not isinstance(cnn_result, dict):
        return {}

    nested = cnn_result.get("cnn")

    if not isinstance(nested, dict):
        nested = cnn_result.get("cnn_result")

    payload = dict(nested) if isinstance(nested, dict) else {}

    explicit_fields = {
        "prediction": ("cnn_prediction",),
        "confidence": ("cnn_confidence",),
        "top_predictions": ("cnn_top_predictions",),
        "model_name": ("cnn_model_name",),
        "model_version": ("cnn_model_version",),
        "confidence_type": ("cnn_confidence_type",),
    }

    for target_key, source_keys in explicit_fields.items():
        value = _first_value(cnn_result, source_keys)

        if value is not None:
            payload.setdefault(target_key, value)

    # Support a direct CNN-only payload. Do not treat a generic
    # prediction as CNN output in a combined CLIP/RAG response.
    has_other_model_payload = any(
        key in cnn_result
        for key in (
            "clip",
            "clip_prediction",
            "clip_confidence",
            "rag_response",
        )
    )

    direct_cnn_keys = (
        "predicted_class",
        "predicted_disease",
        "class_name",
        "cnn_prediction",
    )

    if (
        not payload
        and not has_other_model_payload
        and (
            cnn_result.get("cnn_available") is True
            or any(key in cnn_result for key in direct_cnn_keys)
        )
    ):
        payload = dict(cnn_result)

    return payload


def _cnn_label(
    cnn_result: Optional[dict[str, Any]],
) -> Any:
    payload = _cnn_payload(cnn_result)

    return _first_value(
        payload,
        (
            "prediction",
            "predicted_disease",
            "predicted_class",
            "class_name",
            "disease",
            "label",
            "predicted_label",
        ),
    )


def _cot_payload(
    cot_result: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Support direct and nested Dynamic CoT result structures."""
    if not isinstance(cot_result, dict):
        return {}

    nested_result = cot_result.get("result")
    if isinstance(nested_result, dict):
        return nested_result

    return cot_result


def _cot_label(
    cot_result: Optional[dict[str, Any]],
) -> Any:
    result = _cot_payload(cot_result)

    primary = result.get("primary_diagnosis")

    if not isinstance(primary, dict):
        primary = {}

    value = _first_value(
        primary,
        (
            "name",
            "label",
            "diagnosis",
            "disease",
            "final_diagnosis",
            "condition",
        ),
    )

    if isinstance(value, dict):
        value = _first_value(
            value,
            ("name", "label", "diagnosis", "disease"),
        )

    if value is not None:
        return value

    value = _first_value(
        result,
        (
            "diagnosis",
            "predicted_disease",
            "possible_disease",
            "possible_diagnosis",
            "disease",
            "final_diagnosis",
            "condition",
        ),
    )

    if isinstance(value, dict):
        value = _first_value(
            value,
            ("name", "label", "diagnosis", "disease"),
        )

    return value


def _normalise_label(value: Any) -> str:
    """Normalise labels for conservative text comparison."""
    return " ".join(
        str(value)
        .strip()
        .casefold()
        .replace("_", " ")
        .replace("-", " ")
        .split()
    )


def _format_status(value: Any) -> str:
    """Format status identifiers for display without changing their meaning."""
    return str(value).replace("_", " ").replace("-", " ").strip().title()


def _render_reconciliation_details(
    reconciliation_result: dict[str, Any],
) -> None:
    with st.expander(
        _ui(
            "reconciliation.additional_details",
            "Additional comparison details",
        )
    ):
        for key, value in reconciliation_result.items():
            st.markdown(
                f"**{str(key).replace('_', ' ').title()}**"
            )

            if isinstance(value, (dict, list)):
                st.json(value)
            else:
                st.write(value)


def render_reconciliation_card(
    cnn_result: Optional[dict[str, Any]],
    cot_result: Optional[dict[str, Any]],
    reconciliation_result: Optional[dict[str, Any]] = None,
    *,
    title: str = "CNN + Dynamic CoT Comparison",
) -> None:
    """
    Display comparison information without choosing a winning diagnosis.

    An explicit reconciliation result is displayed as supplied.
    If no reconciliation result is supplied, only an exact-normalised
    label comparison is performed.
    """
    display_title = (
        _ui("reconciliation.title", title)
        if title == "CNN + Dynamic CoT Comparison"
        else title
    )

    st.markdown(f"### 🔄 {display_title}")

    cnn_name = _cnn_label(cnn_result)
    cot_name = _cot_label(cot_result)

    left, right = st.columns(2)

    with left:
        st.markdown(
            f"**{_ui('reconciliation.cnn_result', 'CNN result')}**"
        )
        st.write(
            str(cnn_name)
            if cnn_name is not None
            else _ui(
                "reconciliation.not_available",
                "Not available",
            )
        )

    with right:
        st.markdown(
            f"**{_ui('reconciliation.cot_result', 'Dynamic CoT result')}**"
        )
        st.write(
            str(cot_name)
            if cot_name is not None
            else _ui(
                "reconciliation.not_available",
                "Not available",
            )
        )

    # Display the backend reconciliation result when available.
    if (
        isinstance(reconciliation_result, dict)
        and reconciliation_result
    ):
        status = _first_value(
            reconciliation_result,
            (
                "status",
                "reconciliation_status",
                "agreement_status",
            ),
            _ui(
                "reconciliation.not_specified",
                "Not specified",
            ),
        )

        explanation = _first_value(
            reconciliation_result,
            (
                "explanation",
                "message",
                "reason",
                "summary",
            ),
        )

        follow_up = _first_value(
            reconciliation_result,
            (
                "follow_up_required",
                "requires_follow_up",
                "needs_follow_up",
            ),
        )

        st.markdown(
            f"**{_ui('reconciliation.comparison_status', 'Comparison status')}: "
            f"{_format_status(status)}**"
        )

        if explanation:
            st.info(str(explanation))

        if isinstance(follow_up, bool):
            if follow_up:
                st.warning(
                    _ui(
                        "reconciliation.followup_recommended",
                        "Additional field observations or expert review are recommended.",
                    )
                )
            else:
                st.caption(
                    _ui(
                        "reconciliation.no_followup",
                        "The supplied reconciliation result does not indicate further follow-up.",
                    )
                )
        elif follow_up is not None:
            st.write(
                f"**{_ui('reconciliation.followup', 'Follow-up')}: "
                f"{follow_up}**"
            )

        candidate = _first_value(
            reconciliation_result,
            (
                "final_candidate",
                "final_diagnosis",
                "selected_diagnosis",
            ),
        )

        if candidate:
            st.write(
                f"**{_ui('reconciliation.reported_candidate', 'Candidate reported by reconciliation')}: "
                f"{candidate}**"
            )
            st.caption(
                _ui(
                    "reconciliation.candidate_disclaimer",
                    "Displayed exactly as supplied by the reconciliation output. "
                    "This card does not independently validate or endorse it.",
                )
            )

        _render_reconciliation_details(reconciliation_result)

    # Do not compare labels unless both systems returned a diagnosis.
    elif cnn_name is not None and cot_name is not None:
        if _normalise_label(cnn_name) == _normalise_label(cot_name):
            st.success(
                _ui(
                    "reconciliation.same_label",
                    "The two systems returned the same diagnosis label.",
                )
            )
            st.caption(
                _ui(
                    "reconciliation.same_label_disclaimer",
                    "Matching labels do not by themselves establish diagnostic certainty.",
                )
            )
        else:
            st.warning(
                _ui(
                    "reconciliation.different_results",
                    "The CNN and Dynamic CoT results differ. Neither result is automatically selected as the winner.",
                )
            )
            st.write(
                _ui(
                    "reconciliation.review_guidance",
                    "Review the crop symptoms, image quality, diagnostic answers and supporting evidence. "
                    "Consider further field assessment or advice from an agricultural expert.",
                )
            )

    else:
        st.info(
            _ui(
                "reconciliation.waiting_for_results",
                "A comparison will be shown when both an explicit CNN prediction "
                "and a completed Dynamic CoT diagnosis are available. "
                "The two results remain independent.",
            )
        )

    st.caption(
        _ui(
            "reconciliation.score_disclaimer",
            "CNN model scores and Dynamic CoT symptom-evidence support are "
            "different measures and should not be directly compared numerically.",
        )
    )
