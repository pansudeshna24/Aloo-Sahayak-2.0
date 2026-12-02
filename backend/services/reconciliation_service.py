
"""
CNN + Dynamic Diagnostic CoT Reconciliation Service.

CNN scope:
    8 image classes.

Dynamic CoT scope:
    32 supported conditions, including conditions outside CNN scope.

The service compares completed CNN and CoT results independently.
A provisional CoT diagnosis can be compared without being treated
as a confirmed diagnosis.
"""

import re
from typing import Any, Dict, Optional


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

# Experimental review threshold only. This is NOT a calibrated
# diagnostic confidence threshold.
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


def normalize_disease(name: Optional[str]) -> Optional[str]:
    """Normalize labels before comparing CNN and CoT diagnoses."""

    if name is None:
        return None

    if not isinstance(name, str):
        raise TypeError("Disease name must be a string or None.")

    value = name.strip().lower()

    if not value:
        return None

    value = value.replace("___", " ")
    value = value.replace("__", " ")
    value = value.replace("_", " ")
    value = re.sub(r"\s+", " ", value).strip()

    if value.startswith("potato "):
        value = value[len("potato "):].strip()

    return ALIASES.get(value, value)


def _first_present(data: Dict[str, Any], keys):
    """Return the first non-empty value found in a dictionary."""

    if not isinstance(data, dict):
        return None

    for key in keys:
        value = data.get(key)

        if value is not None and value != "":
            return value

    return None


def _get_cot_primary(cot_result: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the actual primary_diagnosis dictionary."""

    primary = cot_result.get("primary_diagnosis")

    if isinstance(primary, dict):
        return primary

    for container_key in (
        "final_result",
        "diagnostic_result",
        "result",
        "diagnosis_result",
    ):
        container = cot_result.get(container_key)

        if isinstance(container, dict):
            primary = container.get("primary_diagnosis")

            if isinstance(primary, dict):
                return primary

    return {}


def extract_cnn_label(
    cnn_result: Optional[Dict[str, Any]]
) -> Optional[str]:
    """Read the prediction key returned by ConvNeXtInference."""

    if not isinstance(cnn_result, dict):
        return None

    value = _first_present(
        cnn_result,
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
        value = _first_present(
            value,
            ("name", "label", "disease", "prediction"),
        )

    return value if isinstance(value, str) else None


def extract_cnn_confidence(
    cnn_result: Optional[Dict[str, Any]]
) -> Optional[float]:
    """Read CNN softmax score as a percentage."""

    if not isinstance(cnn_result, dict):
        return None

    value = _first_present(
        cnn_result,
        ("confidence", "confidence_score", "score"),
    )

    if value is None:
        return None

    confidence = float(value)

    if not 0.0 <= confidence <= 100.0:
        raise ValueError("CNN confidence must be between 0 and 100.")

    # Support probability form, for example 0.9784.
    if 0.0 < confidence <= 1.0:
        confidence *= 100.0

    return confidence


def extract_cot_label(
    cot_result: Optional[Dict[str, Any]]
) -> Optional[str]:
    """
    Read the actual Dynamic CoT result.

    Your current diagnostic_result.json uses:
        primary_diagnosis.name = "Late blight"
    """

    if not isinstance(cot_result, dict):
        return None

    primary = _get_cot_primary(cot_result)

    value = _first_present(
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
        value = _first_present(
            cot_result,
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
        value = _first_present(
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


def extract_cot_completion(cot_result: Dict[str, Any]) -> bool:
    """
    Determine whether the CoT session has produced its final result.

    The current CLI uses status='possible' when a leading candidate
    exists but its confirmation threshold has not been reached.
    This is still a completed diagnostic session.
    """

    primary = _get_cot_primary(cot_result)

    explicit = _first_present(
        cot_result,
        ("session_completed", "completed", "is_complete"),
    )

    if explicit is None:
        explicit = _first_present(
            primary,
            ("session_completed", "completed", "is_complete"),
        )

    if explicit is not None:
        return bool(explicit)

    status = str(cot_result.get("status", "")).strip().lower()

    completed_statuses = {
        "possible",
        "confirmed",
        "complete",
        "completed",
        "final",
        "success",
    }

    if status in completed_statuses:
        return extract_cot_label(cot_result) is not None

    # A final diagnosis is sufficient evidence of a completed result
    # if the engine does not expose a separate completion flag.
    return extract_cot_label(cot_result) is not None


def extract_cot_confirmation(
    cot_result: Dict[str, Any]
) -> Optional[bool]:
    """
    Extract confirmation separately from diagnosis completion.

    None means the confirmation status was not supplied.
    False means the diagnosis is explicitly provisional/not confirmed.
    """

    primary = _get_cot_primary(cot_result)

    keys = (
        "confirmation_met",
        "confirmation_criteria_met",
        "criteria_met",
        "disease_criteria_met",
        "qa_confirmed",
    )

    value = _first_present(cot_result, keys)

    if value is None:
        value = _first_present(primary, keys)

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {"confirmed", "met", "passed", "yes", "true"}:
            return True

        if normalized in {
            "not confirmed",
            "not met",
            "failed",
            "no",
            "false",
        }:
            return False

    evidence_status = str(
        primary.get("evidence_status", "")
    ).strip().lower()

    if evidence_status in {
        "most_likely_not_confirmed",
        "possible",
        "not_confirmed",
    }:
        return False

    top_status = str(
        cot_result.get("status", "")
    ).strip().lower()

    if top_status in {"possible", "not_confirmed"}:
        return False

    if top_status in {"confirmed"}:
        return True

    return None


def _make_result(
    status: str,
    cnn_disease: Optional[str] = None,
    cot_disease: Optional[str] = None,
    cnn_confidence: Optional[float] = None,
    cot_symptom_support: Optional[float] = None,
    cot_confirmed: Optional[bool] = None,
    final_candidate: Optional[str] = None,
    requires_followup: bool = False,
    action: str = "",
    reason: str = "",
) -> Dict[str, Any]:

    return {
        "status": status,
        "cnn_disease": cnn_disease,
        "cot_disease": cot_disease,
        "cnn_confidence": cnn_confidence,
        "cnn_confidence_type": "softmax_score_not_calibrated",
        "cot_symptom_support_pct": cot_symptom_support,
        "cot_support_type": "symptom_evidence_support_not_probability",
        "cot_confirmed": cot_confirmed,
        "disease_agreement": (
            cnn_disease == cot_disease
            if cnn_disease is not None and cot_disease is not None
            else None
        ),
        "final_candidate": final_candidate,
        "requires_followup": requires_followup,
        "action": action,
        "reason": reason,
    }


def reconcile_diagnoses(
    cnn_result: Optional[Dict[str, Any]],
    cot_result: Optional[Dict[str, Any]],
    confidence_threshold: float = LOW_CNN_CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Compare independent CNN and Dynamic CoT results.

    Important:
    - A possible CoT result is completed, but not confirmed.
    - CNN and CoT can agree provisionally.
    - A CoT condition outside CNN's eight classes is not a disagreement.
    - CNN softmax is not treated as calibrated probability.
    """

    if not 0.0 <= confidence_threshold <= 100.0:
        raise ValueError(
            "confidence_threshold must be between 0 and 100."
        )

    if not isinstance(cot_result, dict):
        return _make_result(
            "INSUFFICIENT_EVIDENCE",
            action="Provide a completed Dynamic CoT result.",
            reason="CoT result is missing or is not a dictionary.",
        )

    if cnn_result is not None and not isinstance(cnn_result, dict):
        raise TypeError("cnn_result must be a dictionary or None.")

    if not extract_cot_completion(cot_result):
        return _make_result(
            "COT_IN_PROGRESS",
            action="Complete the Dynamic CoT diagnostic session.",
            reason="No completed CoT diagnosis was found.",
        )

    cot_label_raw = extract_cot_label(cot_result)
    cot_label = normalize_disease(cot_label_raw)

    if not cot_label:
        return _make_result(
            "INSUFFICIENT_EVIDENCE",
            requires_followup=True,
            action="Check the primary_diagnosis field in the CoT result.",
            reason="No CoT disease name was found.",
        )

    primary = _get_cot_primary(cot_result)

    cot_support = _first_present(
        primary,
        ("confidence_pct", "symptom_support_pct"),
    )

    if cot_support is not None:
        cot_support = float(cot_support)

    confirmation = extract_cot_confirmation(cot_result)

    cnn_label_raw = extract_cnn_label(cnn_result)
    cnn_label = normalize_disease(cnn_label_raw)

    cnn_confidence = (
        extract_cnn_confidence(cnn_result)
        if cnn_result is not None
        else None
    )

    # A CoT diagnosis outside the CNN class list must be retained.
    # It is not a CNN/CoT disagreement.
    if cot_label not in CNN_CLASSES:
        return _make_result(
            "COT_OUTSIDE_CNN_SCOPE",
            cnn_disease=cnn_label,
            cot_disease=cot_label,
            cnn_confidence=cnn_confidence,
            cot_symptom_support=cot_support,
            cot_confirmed=confirmation,
            final_candidate=cot_label,
            requires_followup=(confirmation is not True),
            action=(
                "Retain the CoT diagnosis. The CNN has no matching "
                "class for this condition. Expert verification may "
                "still be required."
            ),
            reason=(
                "The CoT diagnosis is outside the CNN's eight-class scope."
            ),
        )

    # No CNN result: report CoT independently without inventing agreement.
    if cnn_result is None:
        return _make_result(
            "CNN_UNAVAILABLE",
            cot_disease=cot_label,
            cot_symptom_support=cot_support,
            cot_confirmed=confirmation,
            final_candidate=cot_label,
            requires_followup=True,
            action=(
                "Retain the CoT candidate. CNN comparison is unavailable "
                "because no CNN result was supplied."
            ),
            reason="CNN result is unavailable.",
        )

    if not cnn_label or cnn_label not in CNN_CLASSES or cnn_confidence is None:
        return _make_result(
            "INVALID_CNN_RESULT",
            cnn_disease=cnn_label,
            cot_disease=cot_label,
            cnn_confidence=cnn_confidence,
            cot_symptom_support=cot_support,
            cot_confirmed=confirmation,
            final_candidate=cot_label,
            requires_followup=True,
            action="Check the CNN prediction label and confidence fields.",
            reason="CNN output is missing or invalid.",
        )

    # Low CNN score is uncertainty, not proof of disagreement.
    if cnn_confidence < confidence_threshold:
        return _make_result(
            "LOW_CNN_CONFIDENCE",
            cnn_disease=cnn_label,
            cot_disease=cot_label,
            cnn_confidence=cnn_confidence,
            cot_symptom_support=cot_support,
            cot_confirmed=confirmation,
            final_candidate=cot_label,
            requires_followup=True,
            action=(
                "CNN and CoT results are available, but the CNN softmax "
                "score is below the configured experimental review "
                "threshold. Request image review or expert verification."
            ),
            reason=(
                f"CNN softmax score {cnn_confidence:.2f}% is below "
                f"the configured review threshold "
                f"{confidence_threshold:.2f}%."
            ),
        )

    # Both methods identify the same disease.
    if cnn_label == cot_label:

        if confirmation is True:
            status = "AGREEMENT"
            action = (
                "CNN and Dynamic CoT identify the same condition, and "
                "the CoT confirmation criteria are met. Retain this "
                "as the leading candidate, subject to expert review."
            )
            followup = False

        else:
            status = "AGREEMENT_PROVISIONAL"
            action = (
                "CNN and Dynamic CoT identify the same condition. "
                "However, the CoT confirmation criteria have not been "
                "met or confirmation status is unknown. Report this "
                "as a provisional agreement, not a confirmed diagnosis."
            )
            followup = True

        return _make_result(
            status,
            cnn_disease=cnn_label,
            cot_disease=cot_label,
            cnn_confidence=cnn_confidence,
            cot_symptom_support=cot_support,
            cot_confirmed=confirmation,
            final_candidate=cot_label,
            requires_followup=followup,
            action=action,
            reason="Normalized CNN and CoT disease labels match.",
        )

    # Both labels are within CNN scope but do not match.
    return _make_result(
        "DISAGREEMENT",
        cnn_disease=cnn_label,
        cot_disease=cot_label,
        cnn_confidence=cnn_confidence,
        cot_symptom_support=cot_support,
        cot_confirmed=confirmation,
        final_candidate=None,
        requires_followup=True,
        action=(
            "CNN and Dynamic CoT identify different conditions. "
            "Do not automatically select either result. Review the "
            "image and symptom evidence and request expert verification."
        ),
        reason=(
            "Both diagnoses are within CNN scope, but their "
            "normalized disease labels do not match."
        ),
    )


def print_reconciliation_result(result: Dict[str, Any]) -> None:
    """Print a readable reconciliation report."""

    print("\n" + "=" * 70)
    print("CNN + DYNAMIC COT RECONCILIATION REPORT")
    print("=" * 70)

    for key, value in result.items():
        print(f"{key.replace('_', ' ').title():30}: {value}")

    print("=" * 70)


def run_reconciliation_examples() -> None:
    """Run independent reconciliation logic smoke tests."""

    examples = [
        (
            "Confirmed agreement",
            {
                "prediction": "Potato___Early_blight",
                "confidence": 92.0,
            },
            {
                "status": "confirmed",
                "primary_diagnosis": {
                    "name": "Early Blight",
                    "confidence_pct": 90,
                },
            },
            "AGREEMENT",
        ),
        (
            "Provisional agreement",
            {
                "prediction": "Potato___Late_blight",
                "confidence": 97.84,
            },
            {
                "status": "possible",
                "primary_diagnosis": {
                    "name": "Late blight",
                    "confidence_pct": 75,
                    "evidence_status": "most_likely_not_confirmed",
                },
            },
            "AGREEMENT_PROVISIONAL",
        ),
        (
            "Disagreement",
            {
                "prediction": "Potato___Late_blight",
                "confidence": 90.0,
            },
            {
                "status": "confirmed",
                "primary_diagnosis": {"name": "Early Blight"},
            },
            "DISAGREEMENT",
        ),
        (
            "Low CNN confidence",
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
            "CoT outside CNN scope",
            {
                "prediction": "Potato___Early_blight",
                "confidence": 90.0,
            },
            {
                "status": "possible",
                "primary_diagnosis": {
                    "name": "Manganese deficiency"
                },
            },
            "COT_OUTSIDE_CNN_SCOPE",
        ),
        (
            "CNN unavailable",
            None,
            {
                "status": "possible",
                "primary_diagnosis": {"name": "Late blight"},
            },
            "CNN_UNAVAILABLE",
        ),
    ]

    print("\nRUNNING RECONCILIATION EXAMPLES")

    for name, cnn, cot, expected in examples:
        result = reconcile_diagnoses(cnn, cot)
        actual = result["status"]

        print(f"{name}: expected={expected}, actual={actual}")

        if actual != expected:
            raise AssertionError(
                f"{name} failed: expected {expected}, got {actual}"
            )

    print("\nALL RECONCILIATION EXAMPLES PASSED")


if __name__ == "__main__":
    run_reconciliation_examples()
