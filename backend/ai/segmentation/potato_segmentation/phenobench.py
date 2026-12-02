
import importlib
from pathlib import Path

import numpy as np

from .config import (
    DEVICE,
    PHENOBENCH_CHECKPOINT,
    MASK_THRESHOLD,
)


def load_factory(factory_path):
    """
    factory_path format:
        package.module:function_name
    """

    if not factory_path or ":" not in factory_path:
        raise ValueError(
            "A valid PhenoBench model factory is required."
        )

    module_name, function_name = factory_path.split(":", 1)

    module = importlib.import_module(module_name)

    return getattr(module, function_name)


class PhenoBenchPredictor:

    def __init__(self, factory_path):

        checkpoint = Path(PHENOBENCH_CHECKPOINT)

        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"PhenoBench checkpoint missing: {checkpoint}"
            )

        factory = load_factory(factory_path)

        # The factory must return a callable:
        # predict(image_rgb) -> leaf mask or list of leaf masks.
        self.predict_fn = factory(
            checkpoint_path=str(checkpoint),
            device=DEVICE
        )

        if not callable(self.predict_fn):
            raise TypeError(
                "PhenoBench factory must return a callable."
            )

    def predict(self, image_rgb):

        image_rgb = np.asarray(image_rgb)

        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Expected an RGB image.")

        raw_masks = self.predict_fn(image_rgb)

        if raw_masks is None:
            raise RuntimeError(
                "PhenoBench returned no prediction."
            )

        if isinstance(raw_masks, np.ndarray) and raw_masks.ndim == 2:
            raw_masks = [raw_masks]

        masks = []

        for raw_mask in raw_masks:

            mask = np.asarray(raw_mask)

            if mask.ndim != 2:
                raise ValueError(
                    "Each leaf mask must have shape (H, W)."
                )

            if mask.shape != image_rgb.shape[:2]:
                raise ValueError(
                    "Leaf mask dimensions must match input image."
                )

            if mask.dtype == np.bool_:
                binary_mask = mask
            else:
                binary_mask = mask >= MASK_THRESHOLD

            if np.any(binary_mask):
                masks.append(binary_mask.astype(bool))

        return {
            "masks": masks,
            "leaf_count": len(masks),
            "status": "success"
        }
