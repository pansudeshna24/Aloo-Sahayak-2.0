"""
Aloo Sahayak 2.0
Independent CNN Result Card

Displays ConvNeXt/CNN classification output separately from Dynamic CoT.
CNN confidence is a model score, not necessarily a calibrated disease probability.
CLIP/reference-image matches and RAG explanations are displayed as supporting
information only; they are never relabelled as CNN predictions.
"""

from typing import Any, Optional

import streamlit as st

from utils.i18n import t


def _ui(key: str, default: str) -> str:
    """Translate fixed UI text while retaining a safe English fallback."""
    try:
        translated = t(key, default=default)
        return str(translated) if translated is not None else default
    except Exception:
        return default


def _first_value(data: Optional[dict[str, Any]], keys: tuple[str, ...], default=None):
    """Return the first meaningful value from a response dictionary."""
    if not isinstance(data, dict):
        return default

    for key in keys:
        value = data.get(key)
        if value is not None and value != "" and value != [] and value != {}:
            return value

    return default


def _percentage(value: Any) -> Optional[str]:
    """Format a score as a percentage without changing its meaning."""
    if value is None or isinstance(value, bool):
        return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if not 0 <= number <= 100:
        return None

    if number <= 1:
        number *= 100

    return f"{number:.1f}%"


def _cnn_payload(result: dict[str, Any]) -> dict[str, Any]:
    """
    Extract the explicit CNN payload.

    The frontend service normalizer may return either a nested `cnn` object
    or explicit `cnn_*` fields. Do not use the generic top-level `prediction`
    as a CNN prediction: older responses may use that field for CLIP.
    """
    nested = result.get("cnn")
    if not isinstance(nested, dict):
        nested = result.get("cnn_result")

    if isinstance(nested, dict):
        payload = dict(nested)
    else:
        payload = {}

    explicit_prediction = _first_value(
        result,
        ("cnn_prediction",),
    )
    explicit_confidence = _first_value(
        result,
        ("cnn_confidence",),
    )
    explicit_candidates = _first_value(
        result,
        ("cnn_top_predictions",),
    )

    if explicit_prediction is not None:
        payload.setdefault("prediction", explicit_prediction)

    if explicit_confidence is not None:
        payload.setdefault("confidence", explicit_confidence)

    if explicit_candidates is not None:
        payload.setdefault("top_predictions", explicit_candidates)

    for source_key, target_key in (
        ("cnn_model_name", "model_name"),
        ("cnn_model_version", "model_version"),
        ("cnn_confidence_type", "confidence_type"),
    ):
        value = result.get(source_key)
        if value is not None:
            payload.setdefault(target_key, value)

    return payload


def _render_candidate_list(candidates: Any, heading: str) -> None:
    """Render CNN top-k candidates or CLIP matches in a consistent format."""
    if not isinstance(candidates, list) or not candidates:
        return

    with st.expander(heading):
        for index, candidate in enumerate(candidates, start=1):
            if isinstance(candidate, dict):
                name = _first_value(
                    candidate,
                    (
                        "display_name",
                        "disease",
                        "label",
                        "name",
                        "class_name",
                        "prediction",
                    ),
                    _ui("cnn.candidate", "Candidate"),
                )
                score = _first_value(
                    candidate,
                    (
                        "confidence",
                        "score",
                        "similarity_score",
                        "probability",
                    ),
                )
                formatted_score = _percentage(score)
                line = f"**{index}. {name}**"
                if formatted_score:
                    line += f" — {formatted_score}"
                st.markdown(line)

                description = _first_value(
                    candidate,
                    ("description", "reason", "explanation"),
                )
                if description:
                    st.caption(str(description))
            else:
                st.write(f"{index}. {candidate}")



def render_cnn_result_card(
    cnn_result: dict[str, Any] | None,
    *,
    title: str = "Independent CNN Image Result",
) -> None:
    """Render the CNN prediction without merging it with Dynamic CoT."""
    st.markdown(
        f"### 🧠 {_ui('cnn.title', title) if title == 'Independent CNN Image Result' else title}"
    )

    if not isinstance(cnn_result, dict) or not cnn_result:
        st.info(
            _ui(
                "cnn.not_completed",
                "CNN image analysis has not been completed for this session.",
            )
        )
        return

    payload = _cnn_payload(cnn_result)

    # Some callers may pass the CNN result directly. However, a combined
    # CLIP/RAG response may also contain a generic `prediction` field. Do not
    # mistake that field for a CNN prediction.
    has_other_model_payload = any(
        key in cnn_result
        for key in (
            "clip",
            "clip_prediction",
            "clip_confidence",
            "rag_response",
        )
    )
    if (
        not payload
        and not has_other_model_payload
        and any(
            key in cnn_result
            for key in (
                "prediction",
                "predicted_class",
                "predicted_disease",
                "class_name",
                "confidence",
            )
        )
    ):
        payload = cnn_result

    prediction = _first_value(
        payload,
        (
            "prediction",
            "predicted_class",
            "class_name",
            "disease",
            "label",
            "predicted_label",
        ),
    )
    score = _first_value(
        payload,
        ("confidence", "confidence_score", "score", "softmax_score"),
    )

    if prediction:
        st.markdown(f"#### {_ui('cnn.predicted_class', 'Predicted class')}")
        st.markdown(f"## 🥔 {prediction}")
    else:
        nested_status = (
            payload.get("status")
            if isinstance(payload, dict)
            else None
        )
        available = cnn_result.get("cnn_available")
        if available is False or str(nested_status).casefold() in {
            "unavailable", "failed", "error", "not_available"
        }:
            st.warning(
                _ui(
                    "cnn.unavailable",
                    "CNN inference was unavailable in the image-analysis response.",
                )
            )
        else:
            st.warning(
                _ui(
                    "cnn.no_explicit_prediction",
                    "The response did not contain an explicit CNN prediction. "
                    "A CLIP/reference-image label is not substituted for the CNN result.",
                )
            )

    # A score is meaningful as a CNN score only when an explicit CNN
    # prediction exists. Never display an orphaned score as a CNN result.
    formatted_score = _percentage(score) if prediction else None
    if formatted_score is not None:
        st.metric(_ui("cnn.model_score", "CNN model score"), formatted_score)

    model_name = _first_value(
        payload,
        ("model_name", "model", "architecture"),
    )
    model_version = _first_value(
        payload,
        ("model_version", "version"),
    )
    if model_name or model_version:
        model_details = []
        if model_name:
            model_details.append(str(model_name))
        if model_version:
            model_details.append(
                f"{_ui('cnn.version', 'Version')}: {model_version}"
            )
        st.caption(" • ".join(model_details))

    confidence_type = _first_value(
        payload,
        ("confidence_type", "score_type"),
        _ui("cnn.softmax_score", "Softmax model score"),
    )
    st.caption(
        f"{confidence_type}. "
        + _ui(
            "cnn.confidence_disclaimer",
            "This score is the model output and should not "
            "be interpreted as a calibrated probability of disease.",
        )
    )

    candidates = _first_value(
        payload,
        ("top_predictions", "top_candidates", "predictions"),
    )
    if candidates is None:
        candidates = cnn_result.get("cnn_top_predictions")

    # Candidate rankings are shown only when the response contains an
    # explicit CNN prediction, so CLIP candidates cannot look like CNN output.
    if prediction:
        _render_candidate_list(
            candidates,
            _ui("cnn.other_candidates", "Other CNN candidates"),
        )

    # CLIP is a separate visual-similarity signal. Show it distinctly.
    clip_payload = cnn_result.get("clip")
    if not isinstance(clip_payload, dict):
        clip_payload = {}

    clip_prediction = _first_value(
        clip_payload,
        ("prediction", "label", "class_name", "disease"),
        cnn_result.get("clip_prediction"),
    )
    clip_score = _first_value(
        clip_payload,
        ("confidence", "similarity", "similarity_score", "score"),
        cnn_result.get("clip_confidence"),
    )
    if clip_prediction or clip_score is not None:
        with st.expander(
            _ui(
                "cnn.clip_result",
                "Separate CLIP visual-similarity result",
            )
        ):
            if clip_prediction:
                st.write(
                    f"**{_ui('cnn.clip_match', 'CLIP match')}:** {clip_prediction}"
                )
            formatted_clip_score = _percentage(clip_score)
            if formatted_clip_score:
                st.write(
                    f"**{_ui('cnn.similarity_score', 'Similarity score')}:** "
                    f"{formatted_clip_score}"
                )
            st.caption(
                _ui(
                    "cnn.clip_disclaimer",
                    "CLIP similarity is not a CNN classification probability.",
                )
            )

    matched_images = _first_value(
        cnn_result,
        ("matched_ref_images", "reference_matches"),
    )
    _render_candidate_list(
        matched_images,
        _ui("cnn.reference_matches", "Reference image matches"),
    )

    # Deliberately do not render raw backend payloads, segmentation internals,
    # RAG query/status fields, source metadata, or debug JSON in the farmer UI.
