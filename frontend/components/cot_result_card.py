"""
Aloo Sahayak 2.0
Multilingual Dynamic CoT Result Card.

This component presents the workbook-driven symptom diagnosis.
It does not alter the diagnostic result or turn evidence support
into a calibrated probability.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import streamlit as st

from utils.i18n import t


def _tr(key: str, default: str) -> str:
    """Translate fixed interface labels with a safe English fallback."""
    try:
        translated = t(key, default=default)
        return str(translated) if translated not in (None, "") else default
    except Exception:
        return default


def _first_present(data: Any, keys: tuple[str, ...]) -> Any:
    if not isinstance(data, dict):
        return None

    for key in keys:
        value = data.get(key)
        if value is not None and value != "":
            return value

    return None


def _primary_diagnosis(result: Dict[str, Any]) -> Dict[str, Any]:
    """Support primary_diagnosis at the top level or inside result.result."""
    primary = result.get("primary_diagnosis")

    if isinstance(primary, dict):
        return primary

    nested = result.get("result")
    if isinstance(nested, dict):
        nested_primary = nested.get("primary_diagnosis")
        if isinstance(nested_primary, dict):
            return nested_primary

    return {}


def _diagnosis_name(
    result: Dict[str, Any],
    primary: Dict[str, Any],
) -> Any:
    """Find a diagnosis in current nested and legacy flat response schemas."""
    value = _first_present(
        primary,
        ("name", "label", "disease", "diagnosis", "final_diagnosis"),
    )

    if isinstance(value, dict):
        value = _first_present(
            value,
            ("name", "label", "disease", "diagnosis"),
        )

    if value is not None:
        return value

    nested_result = result.get("result")
    if not isinstance(nested_result, dict):
        nested_result = {}

    for source in (nested_result, result):
        value = _first_present(
            source,
            (
                "diagnosis",
                "final_diagnosis",
                "predicted_disease",
                "possible_diagnosis",
                "possible_disease",
                "condition",
                "disease",
            ),
        )

        if isinstance(value, dict):
            value = _first_present(
                value,
                ("name", "label", "disease", "diagnosis"),
            )

        if value is not None:
            return value

    return None


def _format_percent(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)

    return f"{number:.0f}%" if number.is_integer() else f"{number:.2f}%"


def _render_evidence_list(
    value: Any,
    heading: str,
    empty_label: str,
) -> None:
    if not value:
        return

    st.markdown(f"#### {heading}")

    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, dict):
                text = (
                    item.get("question")
                    or item.get("text")
                    or item.get("description")
                    or item.get("symptom")
                    or str(item)
                )
                st.markdown(f"- {text}")
            else:
                st.markdown(f"- {item}")
    else:
        st.write(value)


def _render_primary_details(primary: Dict[str, Any]) -> None:
    """Render the key fields produced by the current diagnostic engine."""
    support = _first_present(
        primary,
        ("confidence_pct", "symptom_support_pct", "evidence_support"),
    )

    if support is not None:
        st.metric(
            _tr("cot.symptom_support", "Symptom-evidence support"),
            _format_percent(support),
        )

    evidence_status = _first_present(
        primary,
        ("evidence_status", "confirmation_status"),
    )
    if evidence_status:
        st.write(
            f"**{_tr('cot.evidence_status', 'Evidence status')}:** "
            f"{str(evidence_status).replace('_', ' ').title()}"
        )

    coverage = _first_present(
        primary,
        ("question_coverage_pct", "coverage_pct"),
    )
    if coverage is not None:
        st.write(
            f"**{_tr('cot.question_coverage', 'Question coverage')}:** "
            f"{_format_percent(coverage)}"
        )

    answered = _first_present(
        primary,
        ("questions_answered", "answered_questions"),
    )
    total = _first_present(
        primary,
        ("total_questions", "question_count"),
    )
    if answered is not None or total is not None:
        count_text = (
            f"{answered if answered is not None else '—'}"
            f" / {total if total is not None else '—'}"
        )
        st.write(
            f"**{_tr('cot.questions_answered', 'Questions answered')}:** "
            f"{count_text}"
        )

    evidence_strength = primary.get("evidence_strength")
    if evidence_strength:
        st.write(
            f"**{_tr('cot.evidence_strength', 'Evidence strength')}:** "
            f"{str(evidence_strength).replace('_', ' ').title()}"
        )


def render_cot_result_card(
    cot_result: Optional[Dict[str, Any]],
    title: str = "Dynamic CoT Diagnostic Result",
) -> None:
    """
    Render a Dynamic CoT result.

    The function signature remains compatible with existing callers:
        render_cot_result_card(result, title="...")
    """
    st.markdown(f"### 🔍 {title}")

    if not isinstance(cot_result, dict) or not cot_result:
        st.info(
            _tr(
                "cot.not_available",
                "A Dynamic CoT diagnosis is not available for this session.",
            )
        )
        return

    primary = _primary_diagnosis(cot_result)
    diagnosis = _diagnosis_name(cot_result, primary)

    if diagnosis:
        st.markdown(
            f"**{_tr('cot.possible_diagnosis', 'Possible diagnosis')}:** "
            f"{diagnosis}"
        )
    else:
        st.warning(
            _tr(
                "cot.diagnosis_missing",
                "The result does not contain a primary diagnosis name.",
            )
        )

    nested_result = cot_result.get("result")
    if not isinstance(nested_result, dict):
        nested_result = {}

    status = _first_present(
        cot_result,
        ("status", "diagnosis_status"),
    )
    if status is None:
        status = _first_present(
            nested_result,
            ("status", "diagnosis_status"),
        )
    if status is None:
        status = _first_present(
            primary,
            ("status", "evidence_status"),
        )

    if status:
        st.write(
            f"**{_tr('cot.diagnostic_status', 'Diagnostic status')}:** "
            f"{str(status).replace('_', ' ').title()}"
        )

    route = _first_present(
        primary,
        ("route", "selected_route", "route_id"),
    )
    if route is None:
        route = _first_present(
            nested_result,
            ("route", "selected_route", "route_id"),
        )
    if route is None:
        route = _first_present(
            cot_result,
            ("route", "selected_route", "route_id"),
        )

    if route is not None:
        st.write(
            f"**{_tr('cot.selected_route', 'Selected diagnostic route')}:** "
            f"{route}"
        )

    _render_primary_details(primary)

    cause = _first_present(
        primary,
        ("cause", "explanation", "description", "final_diagnosis"),
    )
    if cause is None:
        cause = _first_present(
            nested_result,
            ("cause", "explanation", "description"),
        )
    if cause is None:
        cause = _first_present(
            cot_result,
            ("cause", "explanation", "description"),
        )

    if cause:
        st.markdown(
            f"#### {_tr('cot.cause_explanation', 'Cause / symptom explanation')}"
        )
        st.write(cause)

    supporting = _first_present(
        primary,
        ("supporting", "supporting_evidence", "positive_evidence"),
    )
    if supporting is None:
        supporting = _first_present(
            nested_result,
            ("supporting", "supporting_evidence", "positive_evidence"),
        )

    against = _first_present(
        primary,
        ("against", "contradicting", "contradicting_evidence"),
    )
    if against is None:
        against = _first_present(
            nested_result,
            ("against", "contradicting", "contradicting_evidence"),
        )

    _render_evidence_list(
        supporting,
        _tr("cot.supporting_evidence", "Supporting evidence"),
        "",
    )
    _render_evidence_list(
        against,
        _tr("cot.contradicting_evidence", "Evidence requiring review"),
        "",
    )

    recommendation = _first_present(
        primary,
        ("recommendation", "management", "recommended_action"),
    )
    if recommendation is None:
        recommendation = _first_present(
            nested_result,
            ("recommendation", "management", "recommended_action"),
        )
    if recommendation is None:
        recommendation = _first_present(
            cot_result,
            ("recommendation", "management", "recommended_action"),
        )

    if recommendation:
        st.markdown(
            f"#### {_tr('cot.recommendation', 'Recommendation')}"
        )
        st.write(recommendation)

    next_steps = _first_present(
        primary,
        ("next_steps", "next_step", "follow_up"),
    )
    if next_steps is None:
        next_steps = _first_present(
            nested_result,
            ("next_steps", "next_step", "follow_up"),
        )

    if next_steps:
        st.markdown(
            f"#### {_tr('cot.next_steps', 'Next steps')}"
        )
        st.write(next_steps)

    interpretation = _first_present(
        primary,
        ("confidence_interpretation", "interpretation"),
    )
    if interpretation is None:
        interpretation = _first_present(
            nested_result,
            ("confidence_interpretation", "interpretation"),
        )

    if interpretation:
        st.caption(interpretation)
    elif _first_present(
        primary,
        ("confidence_pct", "symptom_support_pct", "evidence_support"),
    ) is not None:
        st.caption(
            _tr(
                "cot.support_not_probability",
                "Symptom-evidence support is an evidence index, not a calibrated probability or laboratory-confirmed diagnostic accuracy.",
            )
        )

    confused_with = primary.get("confused_with")
    if confused_with is None:
        confused_with = nested_result.get("confused_with")

    if confused_with:
        _render_evidence_list(
            confused_with,
            _tr("cot.conditions_to_distinguish", "Conditions to distinguish"),
            "",
        )

    # Preserve useful additional result fields without duplicating the
    # main fields already displayed above.
    excluded = {
        "primary_diagnosis",
        "diagnosis",
        "final_diagnosis",
        "predicted_disease",
        "possible_diagnosis",
        "possible_disease",
        "condition",
        "disease",
        "status",
        "diagnosis_status",
        "route",
        "selected_route",
        "route_id",
        "result",
    }
    extras = {
        key: value
        for key, value in cot_result.items()
        if key not in excluded and value not in (None, "", [], {})
    }

    if extras:
        with st.expander(
            _tr("cot.additional_details", "Additional diagnostic details")
        ):
            for key, value in extras.items():
                label = str(key).replace("_", " ").title()
                st.write(f"**{label}:**")
                if isinstance(value, (dict, list)):
                    st.json(value)
                else:
                    st.write(value)
