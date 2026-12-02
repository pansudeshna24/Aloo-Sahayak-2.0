"""Combine model outputs into a compact, JSON-safe evidence record."""
from __future__ import annotations

from typing import Any


def _first(mapping: Any, *keys: str, default=None):
    if not isinstance(mapping, dict):
        return default

    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value

    return default


def merge_visual_evidence(
    *,
    clip_result: dict[str, Any] | None = None,
    cnn_result: dict[str, Any] | None = None,
    segmentation_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize visual evidence without returning arrays or image objects."""
    clip_result = clip_result or {}
    cnn_result = cnn_result or {}
    segmentation_result = segmentation_result or {}

    severity = segmentation_result.get("severity") or {}
    leaf = segmentation_result.get("leaf_segmentation") or {}
    lesions = segmentation_result.get("disease_segmentation") or {}

    if segmentation_result.get("status") == "success":
        segmentation_observation = {
            "source": "segmentation",
            "status": "success",
            "leaf_count": int(leaf.get("leaf_count", 0) or 0),
            "lesion_pixels": int(lesions.get("lesion_pixels", 0) or 0),
            "severity_percent": severity.get("overall_severity_percent"),
            "severity_status": severity.get("status", "unavailable"),
        }
    else:
        segmentation_observation = {
            "source": "segmentation",
            "status": segmentation_result.get("status", "unavailable"),
            "message": segmentation_result.get("message"),
        }

    cnn_prediction = _first(
        cnn_result,
        "predicted_class",
        "prediction",
        "display_name",
    )
    clip_prediction = _first(
        clip_result,
        "display_name",
        "predicted_class",
        "prediction",
    )

    observations = [segmentation_observation]

    return {
        "prediction": cnn_prediction or clip_prediction,
        "cnn": {
            "prediction": cnn_prediction,
            "confidence": _first(cnn_result, "confidence", "score"),
            "status": cnn_result.get("status", "unavailable"),
        },
        "clip": {
            "prediction": clip_prediction,
            "confidence": _first(clip_result, "confidence", "score"),
            "candidates": clip_result.get("all_candidates", []),
            "status": clip_result.get(
                "status",
                "success" if clip_result else "unavailable",
            ),
        },
        "segmentation": segmentation_observation,
        "evidence": observations,
    }