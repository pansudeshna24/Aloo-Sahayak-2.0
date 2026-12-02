"""Stable facade around the existing potato segmentation package."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from backend.ai.segmentation.potato_segmentation.service import (
    PotatoSegmentationService,
)


def to_rgb_array(image: Any) -> np.ndarray:
    """Convert a PIL image, encoded bytes, or RGB array to uint8 RGB."""
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    elif isinstance(image, (bytes, bytearray)):
        import io

        with Image.open(io.BytesIO(image)) as opened:
            array = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    else:
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("Expected an RGB image with shape (H, W, 3).")
        if array.dtype != np.uint8:
            if np.issubdtype(array.dtype, np.floating) and array.size and array.max() <= 1:
                array = array * 255
            array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3).")
    return np.ascontiguousarray(array)


class SegmentationFacade:
    """Normalizes inputs and exposes a predictable service call."""

    def __init__(self, service: Any | None = None):
        self.service = service if service is not None else PotatoSegmentationService()

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.service, "enabled", True))

    def predict(self, image: Any) -> dict[str, Any]:
        rgb = to_rgb_array(image)
        if not self.enabled:
            return {"status": "disabled", "message": "Segmentation is disabled."}
        result = self.service.predict(rgb)
        if not isinstance(result, dict):
            raise TypeError("Segmentation service must return a dictionary.")
        return result
