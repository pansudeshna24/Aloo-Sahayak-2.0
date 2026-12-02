
import numpy as np
from PIL import Image


def create_overlays(image_rgb, leaf_masks, lesion_mask):

    image = np.asarray(image_rgb, dtype=np.uint8).copy()

    leaf_overlay = image.copy()
    lesion_overlay = image.copy()
    combined_overlay = image.copy()

    # Leaf masks: green
    for mask in leaf_masks:

        mask = np.asarray(mask, dtype=bool)

        leaf_overlay[mask] = (
            0.55 * leaf_overlay[mask]
            + 0.45 * np.array([0, 255, 0])
        ).astype(np.uint8)

        combined_overlay[mask] = (
            0.75 * combined_overlay[mask]
            + 0.25 * np.array([0, 255, 0])
        ).astype(np.uint8)

    # Lesion masks: red
    lesion_mask = np.asarray(lesion_mask, dtype=bool)

    lesion_overlay[lesion_mask] = (
        0.45 * lesion_overlay[lesion_mask]
        + 0.55 * np.array([255, 0, 0])
    ).astype(np.uint8)

    combined_overlay[lesion_mask] = (
        0.35 * combined_overlay[lesion_mask]
        + 0.65 * np.array([255, 0, 0])
    ).astype(np.uint8)

    return {
        "leaf_overlay": Image.fromarray(leaf_overlay),
        "lesion_overlay": Image.fromarray(lesion_overlay),
        "combined_overlay": Image.fromarray(combined_overlay)
    }
