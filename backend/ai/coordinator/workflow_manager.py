"""Coordinate visual analysis and optional downstream diagnosis adapters.

Heavy models are injected by the application at startup. This module does not
load or duplicate CNN, CLIP, CoT, or RAG implementations.
"""
from __future__ import annotations

import base64
import io
import logging
from typing import Any, Callable

import numpy as np
from PIL import Image

from backend.ai.coordinator.evidence_merger import merge_visual_evidence
from backend.ai.segmentation.segmentation_service import (
    SegmentationFacade,
    to_rgb_array,
)

logger = logging.getLogger(__name__)


def _encode_visualizations(value: Any) -> Any:
    """Convert PIL visualizations to data URLs; omit raw NumPy masks."""
    if isinstance(value, Image.Image):
        buffer = io.BytesIO()
        value.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    if isinstance(value, np.ndarray):
        return None

    if isinstance(value, dict):
        return {
            str(key): _encode_visualizations(item)
            for key, item in value.items()
            if not isinstance(item, np.ndarray)
        }

    if isinstance(value, (list, tuple)):
        return [
            _encode_visualizations(item)
            for item in value
            if not isinstance(item, np.ndarray)
        ]

    return value


class WorkflowManager:
    """Run available image stages and return a stable result structure."""

    def __init__(
        self,
        *,
        segmentation_service: Any | None = None,
        clip_analyzer: Any | None = None,
        cnn_predictor: Callable[[np.ndarray], dict[str, Any]] | None = None,
        cot_runner: Callable[..., dict[str, Any]] | None = None,
        rag_runner: Callable[..., dict[str, Any]] | None = None,
        segmentation_fail_open: bool = True,
    ):
        if isinstance(segmentation_service, SegmentationFacade):
            self.segmentation = segmentation_service
        else:
            self.segmentation = SegmentationFacade(segmentation_service)

        self.clip_analyzer = clip_analyzer
        self.cnn_predictor = cnn_predictor
        self.cot_runner = cot_runner
        self.rag_runner = rag_runner
        self.segmentation_fail_open = segmentation_fail_open

    def analyze_visual(self, image: Any) -> dict[str, Any]:
        """Run CNN, CLIP, and segmentation; return API-safe summaries."""
        rgb = to_rgb_array(image)
        pil_image = Image.fromarray(rgb, mode="RGB")

        cnn_result: dict[str, Any] = {"status": "unavailable"}
        clip_result: dict[str, Any] = {"status": "unavailable"}

        if self.cnn_predictor is not None:
            cnn_result = self.cnn_predictor(rgb) or {"status": "unavailable"}

        if self.clip_analyzer is not None:
            clip_result = (
                self.clip_analyzer.analyze_image(pil_image)
                or {"status": "unavailable"}
            )

        try:
            segmentation_result = self.segmentation.predict(rgb)
        except Exception as exc:
            if not self.segmentation_fail_open:
                raise

            logger.exception(
                "Segmentation failed; continuing without segmentation evidence."
            )
            segmentation_result = {
                "status": "error",
                "message": str(exc),
            }

        evidence = merge_visual_evidence(
            cnn_result=cnn_result,
            clip_result=clip_result,
            segmentation_result=segmentation_result,
        )

        return {
            "cnn": cnn_result,
            "clip": clip_result,
            "segmentation": {
                key: value
                for key, value in segmentation_result.items()
                if key not in {
                    "leaf_segmentation",
                    "disease_segmentation",
                    "visualizations",
                }
            },
            "severity": segmentation_result.get("severity"),
            "visualizations": _encode_visualizations(
                segmentation_result.get("visualizations", {})
            ),
            "evidence": evidence,
        }

    def run_downstream(
        self,
        *,
        evidence: dict[str, Any],
        farmer_responses: dict[str, Any] | None = None,
        chat_history: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Call optional CoT and RAG adapters supplied by the application."""
        cot_result = None

        if self.cot_runner is not None:
            cot_result = self.cot_runner(
                image_evidence=evidence,
                farmer_responses=farmer_responses or {},
            )

        rag_result = None

        if self.rag_runner is not None:
            rag_result = self.rag_runner(
                diagnostic_context=cot_result or evidence,
                chat_history=chat_history or [],
            )

        return {
            "diagnosis": cot_result,
            "recommendations": rag_result,
        }