
"""
Temporary disabled implementation of potato segmentation.

Segmentation is intentionally frozen while the remaining
Aloo Sahayak backend is brought online.

This implementation does not load segmentation models,
does not perform inference, and does not affect CNN diagnosis.
"""

from __future__ import annotations

from typing import Any


class PotatoSegmentationService:
    """Safe placeholder for the temporarily disabled segmentation module."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.enabled = False

    def predict(self, image: Any = None) -> dict[str, Any]:
        """Return a disabled response without performing segmentation."""
        return {
            "status": "disabled",
            "enabled": False,
            "message": (
                "Potato image segmentation is temporarily disabled. "
                "Other diagnostic services can continue independently."
            ),
        }

    def close(self) -> None:
        """No resources need to be released."""
        return None
