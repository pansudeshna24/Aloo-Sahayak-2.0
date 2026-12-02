
"""
Test Adapted ConvNeXt-Tiny

Automatically discovers a potato image
and tests the real-image-adapted checkpoint.
"""

from pathlib import Path
import sys

from PIL import Image

from backend.ai.cnn.cnn_classifier import (
    PotatoCNNClassifier
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TEST_IMAGE_DIR = (
    PROJECT_ROOT / "data" / "testing_data_real"
)

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# FIND TEST IMAGE
# ============================================================

def find_test_image():

    # Optionally accept an image path from command line.
    if len(sys.argv) > 1:

        image_path = Path(sys.argv[1]).resolve()

        if not image_path.is_file():

            raise FileNotFoundError(
                f"Provided image does not exist: {image_path}"
            )

        return image_path

    if not TEST_IMAGE_DIR.exists():

        raise FileNotFoundError(
            "Test image directory not found:\n"
            f"{TEST_IMAGE_DIR}\n\n"
            "Provide an image path as a command-line argument."
        )

    images = [

        path

        for path in TEST_IMAGE_DIR.rglob("*")

        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    ]

    if not images:

        raise FileNotFoundError(
            "No supported test images found in:\n"
            f"{TEST_IMAGE_DIR}"
        )

    return sorted(images)[0]


# ============================================================
# MAIN TEST
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("TESTING ADAPTED CONVNEXT-TINY")
    print("=" * 60)

    # 1. Initialize CNN
    classifier = PotatoCNNClassifier()

    # 2. Verify active checkpoint
    assert (
        classifier.model_version == "real_image_adapted"
    ), "Incorrect model version!"

    # 3. Find actual image
    image_path = find_test_image()

    print("\nSelected test image:")
    print(image_path)

    # 4. Load image
    with Image.open(image_path) as source:

        image = source.convert("RGB")

    print("Image size:", image.size)

    # 5. Predict
    result = classifier.predict(image)

    # 6. Display results
    print("\n" + "=" * 60)
    print("CNN PREDICTION")
    print("=" * 60)

    print("Model:", result["model_name"])
    print("Version:", result["model_version"])

    print(
        "Prediction:",
        result["prediction"]
    )

    print(
        "Confidence:",
        result["confidence"],
        "%"
    )

    print("\nALL EIGHT CLASS SCORES")

    for disease, score in result["all_scores"].items():

        print(f"{disease}: {score}%")

    print("\nTOP THREE PREDICTIONS")

    for index, item in enumerate(
        result["top_predictions"],
        start=1
    ):

        print(
            f"{index}. {item['disease']} "
            f"({item['confidence']}%)"
        )

    # 7. Basic assertions
    assert len(result["all_scores"]) == 8

    assert len(result["top_predictions"]) == 3

    assert result["model_version"] == "real_image_adapted"

    assert abs(
        sum(result["probabilities"].values()) - 1.0
    ) < 1e-5

    print("\n" + "=" * 60)
    print("ADAPTED CNN TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":

    main()
