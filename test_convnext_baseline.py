
import argparse
import json

from pathlib import Path
from PIL import Image

from backend.ai.cnn.cnn_classifier import PotatoCNNClassifier


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True,
        help="Path to potato disease image"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    print("\n" + "=" * 65)
    print("CONVNEXT-TINY BASELINE TEST")
    print("=" * 65)

    # Load image
    image = Image.open(image_path).convert("RGB")

    print("\nImage:", image_path)

    # Initialize classifier
    classifier = PotatoCNNClassifier()

    # Predict
    result = classifier.predict(image)

    # Display results
    print("\n" + "-" * 65)

    print("PREDICTION RESULTS")

    print("-" * 65)

    print(
        "\nPredicted disease:",
        result["prediction"]
    )

    print(
        "Confidence:",
        result["confidence"],
        "%"
    )

    print(
        "Model:",
        result["model_name"]
    )

    print(
        "Version:",
        result["model_version"]
    )

    print("\nALL CLASS SCORES")

    for disease, score in result["all_scores"].items():

        print(
            f"{disease:<30} {score:>7.2f}%"
        )

    print("\nTOP THREE PREDICTIONS")

    for item in result["top_predictions"]:

        print(
            f"{item['disease']}: "
            f"{item['confidence']:.2f}%"
        )

    # Validate probabilities
    total_probability = sum(
        result["all_scores"].values()
    )

    print(
        "\nProbability total:",
        round(total_probability, 2),
        "%"
    )

    assert len(result["all_scores"]) == 8

    assert abs(total_probability - 100) < 0.1

    # Save output
    output_path = (
        Path(__file__).resolve().parent
        / "convnext_baseline_test_result.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=4
        )

    print("\nTest successful.")

    print("Results saved:", output_path)


if __name__ == "__main__":

    main()
