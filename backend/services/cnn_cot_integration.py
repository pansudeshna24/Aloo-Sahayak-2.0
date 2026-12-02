
"""
CNN + Dynamic CoT Integration Wrapper.

Run this only after the independent Dynamic CoT session has completed.

The CNN is executed independently on the supplied image.
The CoT result is passed unchanged to the reconciliation service.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

from PIL import Image, ImageOps

from backend.ai.cnn.cnn_classifier import PotatoCNNClassifier
from backend.services.reconciliation_service import (
    reconcile_diagnoses,
    print_reconciliation_result,
)


ImageInput = Optional[Union[Image.Image, str, Path]]


def _prepare_image(image: ImageInput):
    """
    Accept:
        - PIL Image
        - image file path
        - None

    Return a normalized RGB PIL image or None.
    """

    if image is None:
        return None

    if isinstance(image, (str, Path)):
        image_path = Path(image)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"CNN input image not found: {image_path}"
            )

        with Image.open(image_path) as source:
            return (
                ImageOps.exif_transpose(source)
                .convert("RGB")
                .copy()
            )

    if isinstance(image, Image.Image):
        return (
            ImageOps.exif_transpose(image)
            .convert("RGB")
            .copy()
        )

    raise TypeError(
        "image must be a PIL image, image path, or None."
    )


def run_cnn_cot_reconciliation(
    image: ImageInput,
    cot_result: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run CNN and reconcile its result with an already completed CoT result.

    Parameters
    ----------
    image:
        PIL image, image file path, or None.

    cot_result:
        Complete dictionary returned by the Dynamic CoT CLI/engine.

    Returns
    -------
    Dictionary containing:
        cnn_result
        cot_result
        reconciliation
    """

    if not isinstance(cot_result, dict):
        raise TypeError(
            "cot_result must be the dictionary returned by Dynamic CoT."
        )

    cnn_result = None

    prepared_image = _prepare_image(image)

    if prepared_image is not None:
        classifier = PotatoCNNClassifier()
        cnn_result = classifier.predict(prepared_image)

    reconciliation = reconcile_diagnoses(
        cnn_result=cnn_result,
        cot_result=cot_result,
    )

    print("\n" + "=" * 70)
    print("INDEPENDENT CNN ANALYSIS")
    print("=" * 70)

    if cnn_result is None:
        print("CNN analysis was not performed: no image supplied.")
    else:
        print("Prediction:", cnn_result.get("prediction"))
        print("Confidence:", cnn_result.get("confidence"), "%")
        print(
            "Confidence type:",
            cnn_result.get("confidence_type"),
        )
        print("Model:", cnn_result.get("model_name"))
        print("Version:", cnn_result.get("model_version"))

        print("\nAll CNN class scores:")

        for disease, score in cnn_result.get(
            "all_scores", {}
        ).items():
            print(f"  {disease}: {score}%")

    print("\n" + "=" * 70)
    print("INDEPENDENT DYNAMIC COT ANALYSIS")
    print("=" * 70)

    primary = cot_result.get("primary_diagnosis", {})

    print("Session ID:", cot_result.get("session_id"))
    print("CoT status:", cot_result.get("status"))
    print("Route:", cot_result.get("route"))

    if isinstance(primary, dict):
        print("CoT disease:", primary.get("name"))
        print(
            "Symptom evidence support:",
            primary.get("confidence_pct"),
            "%",
        )
        print(
            "Evidence status:",
            primary.get("evidence_status"),
        )

    print("\n" + "=" * 70)
    print_reconciliation_result(reconciliation)

    return {
        "cnn_result": cnn_result,
        "cot_result": cot_result,
        "reconciliation": reconciliation,
    }
