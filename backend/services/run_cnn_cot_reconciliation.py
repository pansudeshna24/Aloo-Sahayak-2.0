
"""
Terminal runner for independent CNN, Dynamic CoT and reconciliation.

Example:
python -m backend.services.run_cnn_cot_reconciliation `
    --image "data/testing_data_real/Potato Late Blight/A late blight (1).jpg" `
    --cot-json "diagnostic_result.json"
"""

import argparse
import json
from pathlib import Path

from backend.services.cnn_cot_integration import (
    run_cnn_cot_reconciliation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("The CoT JSON must contain a JSON object.")

    return data


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run independent potato CNN and Dynamic CoT analyses, "
            "then generate their reconciliation report."
        )
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the potato image used for CNN analysis.",
    )

    parser.add_argument(
        "--cot-json",
        default="diagnostic_result.json",
        help="Path to the completed Dynamic CoT JSON result.",
    )

    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory in which to save the reports.",
    )

    args = parser.parse_args()

    image_path = Path(args.image)
    cot_json_path = Path(args.cot_json)
    output_dir = Path(args.output_dir)

    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path

    if not cot_json_path.is_absolute():
        cot_json_path = PROJECT_ROOT / cot_json_path

    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    print("\n" + "=" * 70)
    print("POTATO DISEASE: CNN + DYNAMIC COT TEST")
    print("=" * 70)

    print("\nImage:", image_path)
    print("CoT JSON:", cot_json_path)
    print("Output directory:", output_dir)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    cot_result = load_json(cot_json_path)

    print("\nCompleted CoT result loaded.")
    print("CoT status:", cot_result.get("status"))

    # Run CNN independently, then compare with the existing CoT result.
    result = run_cnn_cot_reconciliation(
        image=image_path,
        cot_result=cot_result,
    )

    cnn_result = result["cnn_result"]
    cot_output = result["cot_result"]
    reconciliation = result["reconciliation"]

    # 1. Save the independent CNN result.
    save_json(
        output_dir / "cnn_analysis.json",
        cnn_result,
    )

    # 2. Save the independent CoT result.
    save_json(
        output_dir / "cot_analysis.json",
        cot_output,
    )

    # 3. Save the reconciliation result.
    save_json(
        output_dir / "reconciliation_report.json",
        reconciliation,
    )

    # 4. Save a combined report containing all three results.
    save_json(
        output_dir / "complete_diagnosis_report.json",
        result,
    )

    print("\n" + "=" * 70)
    print("TEST EXECUTION COMPLETED")
    print("=" * 70)

    print("\nCNN prediction:")
    print(
        cnn_result.get("prediction")
        if cnn_result else "Not available"
    )

    print("\nCoT diagnosis:")
    primary = cot_output.get("primary_diagnosis", {})
    print(
        primary.get("name")
        if isinstance(primary, dict)
        else "Not available"
    )

    print("\nReconciliation status:")
    print(reconciliation.get("status"))

    print("\nDisease agreement:")
    print(reconciliation.get("disease_agreement"))

    print("\nFinal candidate:")
    print(reconciliation.get("final_candidate"))

    print("\nReports saved:")
    print(output_dir / "cnn_analysis.json")
    print(output_dir / "cot_analysis.json")
    print(output_dir / "reconciliation_report.json")
    print(output_dir / "complete_diagnosis_report.json")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
