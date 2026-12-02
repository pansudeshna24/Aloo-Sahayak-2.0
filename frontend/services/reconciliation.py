
"""
services/reconciliation.py

CNN + Dynamic Diagnostic CoT reconciliation.

CNN: 8 supported image classes.
Dynamic CoT: wider workbook-driven disease/condition scope.

Neither model automatically overrides the other.
"""

import re
from typing import Any, Optional


CNN_CLASSES = {
    "early blight",
    "late blight",
    "healthy",
    "black scurf",
    "blackleg",
    "dry rot",
    "common scab",
    "pink rot",
}

LOW_CNN_CONFIDENCE_THRESHOLD = 65.0

ALIASES = {
    "early blight": "early blight",
    "late blight": "late blight",
    "healthy": "healthy",
    "potato healthy": "healthy",
    "black scurf": "black scurf",
    "blackleg": "blackleg",
    "black leg": "blackleg",
    "common scab": "common scab",
    "dry rot": "dry rot",
    "pink rot": "pink rot",
}


def normalize_disease(value: Optional[str]) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None

    value = value.strip().lower()
    value = value.replace("___", " ")
    value = value.replace("__", " ")
    value = value.replace("_", " ")
    value = re.sub(r"\s+", " ", value).strip()

    if value.startswith("potato "):
        value = value[7:].strip()

    return ALIASES.get(value, value)


def _first(data, keys, default=None):
    if not isinstance(data, dict):
        return default

    for key in keys:
        value = data.get(key)
        if value not in (None, "", [], {}):
            return value

    return default


def _cnn_payload(result):
    """Support direct and nested CNN response structures."""

    if not isinstance(result, dict):
        return {}

    for key in ("cnn", "cnn_result", "prediction_result"):
        nested = result.get(key)
        if isinstance(nested, dict):
            return nested

    return result


def _cot_primary(result):
    if not isinstance(result, dict):
        return {}

    primary = result.get("primary_diagnosis")
    if isinstance(primary, dict):
        return primary

    for key in (
        "final_result",
        "diagnostic_result",
        "result",
        "diagnosis_result",
    ):
        container = result.get(key)
        if isinstance(container, dict):
            primary = container.get("primary_diagnosis")
            if isinstance(primary, dict):
                return primary

    return {}


def extract_cnn_label(result):
    payload = _cnn_payload(result)

    value = _first(
        payload,
        (
            "prediction",
            "predicted_disease",
            "predicted_class",
            "class_name",
            "disease",
            "label",
        ),
    )

    if isinstance(value, dict):
        value = _first(
            value,
            ("name", "label", "disease", "prediction"),
        )

    return value if isinstance(value, str) else None


def extract_cnn_confidence(result):
    payload = _cnn_payload(result)

    value = _first(
        payload,
        (
            "confidence",
            "confidence_score",
            "score",
            "softmax_score",
        ),
    )

    if value is None:
        return None

    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None

    if not 0 <= confidence <= 100:
        return None

    if 0 < confidence <= 1:
        confidence *= 100

    return confidence


def extract_cot_label(result):
    if not isinstance(result, dict):
        return None

    primary = _cot_primary(result)

    value = _first(
        primary,
        (
            "name",
            "label",
            "disease",
            "diagnosis",
            "final_diagnosis",
        ),
    )

    if value is None:
        value = _first(
            result,
            (
                "diagnosis",
                "final_diagnosis",
                "predicted_disease",
                "possible_diagnosis",
                "condition",
                "disease",
            ),
        )

    if isinstance(value, dict):
        value = _first(
            value,
            ("name", "label", "disease", "diagnosis"),
        )

    if not isinstance(value, str):
        return None

    value = re.sub(
        r"^(possible diagnosis|final diagnosis|diagnosis)\s*:\s*",
        "",
        value.strip(),
        flags=re.IGNORECASE,
    )

    return value or None


def extract_cot_completion(result):
    if not isinstance(result, dict):
        return False

    primary = _cot_primary(result)

    explicit = _first(
        result,
        ("session_completed", "completed", "is_complete"),
    )

    if explicit is None:
        explicit = _first(
            primary,
            ("session_completed", "completed", "is_complete"),
        )

    if explicit is not None:
        if isinstance(explicit, str):
            return explicit.strip().lower() in {
                "true", "yes", "completed", "complete"
            }
        return bool(explicit)

    status = str(result.get("status", "")).lower().strip()

    if status in {
        "possible", "confirmed", "complete",
        "completed", "final", "success",
    }:
        return extract_cot_label(result) is not None

    return False


def extract_cot_confirmation(result):
    primary = _cot_primary(result)

    keys = (
        "confirmation_met",
        "confirmation_criteria_met",
        "criteria_met",
        "disease_criteria_met",
        "qa_confirmed",
    )

    value = _first(result, keys)
    if value is None:
        value = _first(primary, keys)

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)

    if isinstance(value, str):
        value = value.strip().lower()

        if value in {"confirmed", "met", "passed", "yes", "true"}:
            return True

        if value in {
            "not confirmed", "not met", "failed", "no", "false"
        }:
            return False

    evidence = str(
        primary.get("evidence_status", "")
    ).lower()

    if evidence in {
        "most_likely_not_confirmed",
        "possible",
        "not_confirmed",
    }:
        return False

    status = str(result.get("status", "")).lower()

    if status in {"possible", "not_confirmed"}:
        return False

    if status == "confirmed":
        return True

    return None


def _make_result(
    status,
    cnn_disease=None,
    cot_disease=None,
    cnn_confidence=None,
    cot_support=None,
    cot_confirmed=None,
    final_candidate=None,
    requires_followup=True,
    action="",
    reason="",
):
    agreement = None

    if cnn_disease is not None and cot_disease is not None:
        agreement = cnn_disease == cot_disease

    return {
        "status": status,
        "cnn_disease": cnn_disease,
        "cot_disease": cot_disease,
        "cnn_confidence": cnn_confidence,
        "cnn_confidence_type": "softmax_score_not_calibrated",
        "cot_symptom_support_pct": cot_support,
        "cot_support_type": (
            "symptom_evidence_support_not_probability"
        ),
        "cot_confirmed": cot_confirmed,
        "disease_agreement": agreement,
        "final_candidate": final_candidate,
        "requires_followup": requires_followup,
        "action": action,
        "reason": reason,
        # Compatibility with reconciliation_card.py
        "explanation": reason,
        "follow_up_required": requires_followup,
    }


def reconcile_diagnoses(
    cnn_result,
    cot_result,
    confidence_threshold=LOW_CNN_CONFIDENCE_THRESHOLD,
):
    if not 0 <= confidence_threshold <= 100:
        raise ValueError(
            "confidence_threshold must be between 0 and 100."
        )

    if not isinstance(cot_result, dict):
        return _make_result(
            "INSUFFICIENT_EVIDENCE",
            action="Provide a completed Dynamic CoT result.",
            reason="Dynamic CoT result is missing.",
        )

    if cnn_result is not None and not isinstance(cnn_result, dict):
        raise TypeError("CNN result must be a dictionary or None.")

    if not extract_cot_completion(cot_result):
        return _make_result(
            "COT_IN_PROGRESS",
            action="Complete the Dynamic CoT session.",
            reason="No completed CoT diagnosis was found.",
        )

    cot_raw = extract_cot_label(cot_result)
    cot_label = normalize_disease(cot_raw)

    if not cot_label:
        return _make_result(
            "INSUFFICIENT_EVIDENCE",
            action="Inspect the primary_diagnosis field.",
            reason="No CoT disease label was found.",
        )

    primary = _cot_primary(cot_result)

    support = _first(
        primary,
        ("confidence_pct", "symptom_support_pct"),
    )

    try:
        support = float(support) if support is not None else None
    except (TypeError, ValueError):
        support = None

    confirmation = extract_cot_confirmation(cot_result)

    cnn_label = normalize_disease(extract_cnn_label(cnn_result))
    cnn_confidence = extract_cnn_confidence(cnn_result)

    # CoT conditions outside the eight CNN classes are not
    # CNN/CoT disagreements.
    if cot_label not in CNN_CLASSES:
        return _make_result(
            "COT_OUTSIDE_CNN_SCOPE",
            cnn_disease=cnn_label,
            cot_disease=cot_label,
            cnn_confidence=cnn_confidence,
            cot_support=support,
            cot_confirmed=confirmation,
            final_candidate=cot_label,
            action=(
                "Retain the CoT candidate. This condition is outside "
                "the CNN's eight-class scope. Seek verification."
            ),
            reason="The CoT condition is outside CNN class coverage.",
        )

    if cnn_result is None:
        return _make_result(
            "CNN_UNAVAILABLE",
            cot_disease=cot_label,
            cot_support=support,
            cot_confirmed=confirmation,
            final_candidate=cot_label,
            action="Retain the CoT candidate; CNN is unavailable.",
            reason="No CNN result was supplied.",
        )

    if cnn_label not in CNN_CLASSES or cnn_confidence is None:
        return _make_result(
            "INVALID_CNN_RESULT",
            cnn_disease=cnn_label,
            cot_disease=cot_label,
            cnn_confidence=cnn_confidence,
            cot_support=support,
            cot_confirmed=confirmation,
            final_candidate=cot_label,
            action="Check the CNN prediction and confidence fields.",
            reason="CNN output is missing or invalid.",
        )

    if cnn_confidence < confidence_threshold:
        return _make_result(
            "LOW_CNN_CONFIDENCE",
            cnn_disease=cnn_label,
            cot_disease=cot_label,
            cnn_confidence=cnn_confidence,
            cot_support=support,
            cot_confirmed=confirmation,
            final_candidate=cot_label,
            action=(
                "CNN confidence is below the experimental review "
                "threshold. Review the image and symptom evidence. "
                "Do not treat the CoT candidate as automatically confirmed."
            ),
            reason=(
                f"CNN softmax score {cnn_confidence:.2f}% is below "
                f"the review threshold {confidence_threshold:.2f}%."
            ),
        )

    if cnn_label == cot_label:
        if confirmation is True:
            status = "AGREEMENT"
            followup = False
            action = (
                "CNN and CoT agree, and CoT confirmation criteria "
                "are met. Retain as the leading candidate, subject "
                "to expert review."
            )
        else:
            status = "AGREEMENT_PROVISIONAL"
            followup = True
            action = (
                "CNN and CoT agree, but CoT confirmation is not "
                "established. Report a provisional agreement."
            )

        return _make_result(
            status,
            cnn_disease=cnn_label,
            cot_disease=cot_label,
            cnn_confidence=cnn_confidence,
            cot_support=support,
            cot_confirmed=confirmation,
            final_candidate=cot_label,
            requires_followup=followup,
            action=action,
            reason="Normalized CNN and CoT labels match.",
        )

    return _make_result(
        "DISAGREEMENT",
        cnn_disease=cnn_label,
        cot_disease=cot_label,
        cnn_confidence=cnn_confidence,
        cot_support=support,
        cot_confirmed=confirmation,
        final_candidate=None,
        action=(
            "CNN and CoT disagree. Do not automatically choose "
            "either diagnosis. Review the uploaded image, field "
            "observations and symptom evidence."
        ),
        reason="The normalized disease labels do not match.",
    )


# The current diagnostic_mode.py calls this function.
def reconcile_results(
    cnn_result,
    cot_result,
    cnn_class_names=None,
    low_confidence_threshold=LOW_CNN_CONFIDENCE_THRESHOLD,
):
    return reconcile_diagnoses(
        cnn_result=cnn_result,
        cot_result=cot_result,
        confidence_threshold=low_confidence_threshold,
    )


def print_reconciliation_result(result):
    print("\n" + "=" * 65)
    print("CNN + DYNAMIC COT RECONCILIATION")
    print("=" * 65)

    for key, value in result.items():
        print(f"{key.replace('_', ' ').title()}: {value}")

    print("=" * 65)


if __name__ == "__main__":
    examples = [
        (
            {
                "prediction": "Potato___Early_blight",
                "confidence": 92,
            },
            {
                "status": "confirmed",
                "primary_diagnosis": {"name": "Early Blight"},
            },
            "AGREEMENT",
        ),
        (
            {
                "prediction": "Potato___Late_blight",
                "confidence": 97.84,
            },
            {
                "status": "possible",
                "primary_diagnosis": {
                    "name": "Late blight",
                    "evidence_status": "most_likely_not_confirmed",
                },
            },
            "AGREEMENT_PROVISIONAL",
        ),
        (
            {
                "prediction": "Potato___Late_blight",
                "confidence": 90,
            },
            {
                "status": "confirmed",
                "primary_diagnosis": {"name": "Early Blight"},
            },
            "DISAGREEMENT",
        ),
        (
            {
                "prediction": "Potato___Late_blight",
                "confidence": 49.43,
            },
            {
                "status": "possible",
                "primary_diagnosis": {"name": "Late blight"},
            },
            "LOW_CNN_CONFIDENCE",
        ),
        (
            None,
            {
                "status": "possible",
                "primary_diagnosis": {"name": "Late blight"},
            },
            "CNN_UNAVAILABLE",
        ),
    ]

    for cnn, cot, expected in examples:
        output = reconcile_results(cnn, cot)
        assert output["status"] == expected, (
            expected,
            output["status"],
        )

    print("All reconciliation smoke tests passed.")
