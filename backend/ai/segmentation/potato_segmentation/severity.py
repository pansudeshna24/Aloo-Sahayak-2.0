
import numpy as np


def calculate_severity(leaf_masks, lesion_mask):

    lesion_mask = np.asarray(lesion_mask, dtype=bool)

    if lesion_mask.ndim != 2:
        raise ValueError("Lesion mask must be 2D.")

    if not leaf_masks:
        return {
            "status": "unavailable",
            "reason": "No leaves detected.",
            "overall_severity_percent": None,
            "leaf_wise_severity": [],
            "total_leaf_pixels": 0,
            "total_lesion_pixels": 0
        }

    leaf_union = np.zeros_like(
        lesion_mask, dtype=bool
    )

    leaf_results = []

    total_leaf_pixels = 0
    total_affected_pixels = 0

    for index, leaf_mask in enumerate(leaf_masks):

        leaf_mask = np.asarray(leaf_mask, dtype=bool)

        if leaf_mask.shape != lesion_mask.shape:
            raise ValueError("Mask dimensions do not match.")

        leaf_pixels = int(leaf_mask.sum())

        if leaf_pixels == 0:
            continue

        affected_mask = leaf_mask & lesion_mask

        affected_pixels = int(affected_mask.sum())

        severity = (
            affected_pixels / leaf_pixels
        ) * 100.0

        leaf_union |= leaf_mask

        total_leaf_pixels += leaf_pixels
        total_affected_pixels += affected_pixels

        leaf_results.append({
            "leaf_id": index + 1,
            "leaf_area_pixels": leaf_pixels,
            "lesion_area_pixels": affected_pixels,
            "severity_percent": round(severity, 2)
        })

    if total_leaf_pixels == 0:
        return {
            "status": "unavailable",
            "reason": "No valid leaf pixels.",
            "overall_severity_percent": None,
            "leaf_wise_severity": [],
            "total_leaf_pixels": 0,
            "total_lesion_pixels": 0
        }

    # Union-based calculation avoids double-counting
    # overlapping leaf masks.
    overall_leaf_pixels = int(leaf_union.sum())

    overall_lesion_pixels = int(
        (leaf_union & lesion_mask).sum()
    )

    overall_severity = (
        overall_lesion_pixels / overall_leaf_pixels
    ) * 100.0

    return {
        "status": "success",
        "overall_severity_percent": round(
            overall_severity, 2
        ),
        "leaf_wise_severity": leaf_results,
        "total_leaf_pixels": overall_leaf_pixels,
        "total_lesion_pixels": overall_lesion_pixels
    }
