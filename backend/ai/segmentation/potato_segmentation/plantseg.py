
import importlib
from pathlib import Path

import numpy as np

from .config import (
    DEVICE,
    PLANTSEG_CHECKPOINT,
    MASK_THRESHOLD,
    MIN_LESION_PIXELS,
)


def load_factory(factory_path):

    if not factory_path or ":" not in factory_path:
        raise ValueError(
            "A valid PlantSeg model factory is required."
        )

    module_name, function_name = factory_path.split(":", 1)

    module = importlib.import_module(module_name)

    return getattr(module, function_name)


class PlantSegPredictor:

    def __init__(self, factory_path):

        checkpoint = Path(PLANTSEG_CHECKPOINT)

        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"PlantSeg checkpoint missing: {checkpoint}"
            )

        factory = load_factory(factory_path)

        # Factory returns:
        # predict(image_rgb) -> lesion mask (H, W)
        self.predict_fn = factory(
            checkpoint_path=str(checkpoint),
            device=DEVICE
        )

        if not callable(self.predict_fn):
            raise TypeError(
                "PlantSeg factory must return a callable."
            )

    def predict(self, image_rgb):

        image_rgb = np.asarray(image_rgb)

        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Expected an RGB image.")

        raw_mask = self.predict_fn(image_rgb)

        if raw_mask is None:
            raise RuntimeError(
                "PlantSeg returned no prediction."
            )

        mask = np.asarray(raw_mask)

        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]

        if mask.ndim != 2:
            raise ValueError(
                "Lesion mask must have shape (H, W)."
            )

        if mask.shape != image_rgb.shape[:2]:
            raise ValueError(
                "Lesion mask dimensions must match input image."
            )

        if mask.dtype == np.bool_:
            binary_mask = mask
        else:
            binary_mask = mask >= MASK_THRESHOLD

        binary_mask = binary_mask.astype(bool)

        if int(binary_mask.sum()) < MIN_LESION_PIXELS:
            binary_mask[:] = False

        return {
            "mask": binary_mask,
            "lesion_pixels": int(binary_mask.sum()),
            "status": "success"
        }
