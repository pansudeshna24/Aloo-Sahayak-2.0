"""
Analyze errors from the real-world CNN evaluation.

Input:
    results/real_world_cnn/real_world_image_predictions.csv

Outputs:
    results/real_world_cnn/
        error_analysis_summary.json
        confusion_pairs.csv
        early_blight_errors.csv
        late_blight_errors.csv
        high_confidence_wrong_predictions.csv
        confidence_statistics.csv

IMPORTANT:
    - This script does NOT train the model.
    - This script does NOT modify the original testing data.
    - This script does NOT modify the CNN model.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_CSV = (
    PROJECT_ROOT
    / "results"
    / "real_world_cnn"
    / "real_world_image_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "real_world_cnn"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_column(df, possible_names):
    """
    Find a dataframe column using several possible names.
    Matching is case-insensitive.
    """

    normalized = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for name in possible_names:
        key = name.strip().lower()

        if key in normalized:
            return normalized[key]

    return None


def normalize_label(label):
    """
    Normalize class labels so comparisons are consistent.
    """

    if pd.isna(label):
        return ""

    label = str(label).strip()

    replacements = {
        "Potato___Early_blight": "Early Blight",
        "Potato___Late_blight": "Late Blight",
        "Potato___healthy": "Healthy",
        "Potato Early Blight": "Early Blight",
        "Potato Late Blight": "Late Blight",
        "Potato Initital Late Blight": "Late Blight",
        "Potato Initial Late Blight": "Late Blight",
    }

    return replacements.get(label, label)


# ============================================================
# LOAD CSV
# ============================================================

print("=" * 70)
print("REAL-WORLD CNN ERROR ANALYSIS")
print("=" * 70)

print("\nInput file:")
print(INPUT_CSV)

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"\nPrediction CSV was not found:\n{INPUT_CSV}\n\n"
        "Run the real-world CNN evaluation first."
    )


df = pd.read_csv(INPUT_CSV)

print("\nCSV loaded successfully.")
print(f"Number of rows: {len(df)}")

print("\nAvailable columns:")
for column in df.columns:
    print(f"  - {column}")


# ============================================================
# IDENTIFY IMPORTANT COLUMNS
# ============================================================

actual_col = find_column(
    df,
    [
        "actual",
        "actual_class",
        "true_class",
        "true_label",
        "ground_truth",
        "ground_truth_class",
        "label",
    ],
)

predicted_col = find_column(
    df,
    [
        "predicted",
        "predicted_class",
        "prediction",
        "predicted_label",
    ],
)

confidence_col = find_column(
    df,
    [
        "confidence",
        "prediction_confidence",
        "confidence_score",
        "probability",
        "max_probability",
    ],
)

image_col = find_column(
    df,
    [
        "image",
        "image_path",
        "filename",
        "file",
        "filepath",
    ],
)


if actual_col is None:
    raise ValueError(
        "\nCould not identify the ACTUAL/TRUE class column.\n"
        f"Available columns: {list(df.columns)}"
    )

if predicted_col is None:
    raise ValueError(
        "\nCould not identify the PREDICTED class column.\n"
        f"Available columns: {list(df.columns)}"
    )


print("\nDetected columns:")
print(f"  Actual     : {actual_col}")
print(f"  Predicted  : {predicted_col}")
print(f"  Confidence : {confidence_col}")
print(f"  Image      : {image_col}")


# ============================================================
# NORMALIZE LABELS
# ============================================================

df["_actual_normalized"] = df[actual_col].apply(normalize_label)
df["_predicted_normalized"] = df[predicted_col].apply(normalize_label)


# ============================================================
# CONFIDENCE CONVERSION
# ============================================================

if confidence_col is not None:

    df["_confidence"] = pd.to_numeric(
        df[confidence_col],
        errors="coerce"
    )

    # Handle confidence values stored as percentages.
    valid_confidence = df["_confidence"].dropna()

    if len(valid_confidence) > 0:

        if valid_confidence.max() > 1.0:
            df["_confidence"] = df["_confidence"] / 100.0

else:

    df["_confidence"] = np.nan


# ============================================================
# CORRECT / INCORRECT
# ============================================================

df["_correct"] = (
    df["_actual_normalized"]
    == df["_predicted_normalized"]
)


correct_count = int(df["_correct"].sum())
incorrect_count = int((~df["_correct"]).sum())

accuracy = (
    correct_count / len(df)
    if len(df) > 0
    else 0
)


print("\n" + "=" * 70)
print("OVERALL RESULTS")
print("=" * 70)

print(f"Total images     : {len(df)}")
print(f"Correct          : {correct_count}")
print(f"Incorrect        : {incorrect_count}")
print(f"Accuracy         : {accuracy * 100:.2f}%")


# ============================================================
# CONFUSION PAIRS
# ============================================================

errors = df[~df["_correct"]].copy()

if len(errors) > 0:

    confusion_pairs = (
        errors
        .groupby(
            [
                "_actual_normalized",
                "_predicted_normalized",
            ]
        )
        .size()
        .reset_index(name="count")
        .sort_values(
            "count",
            ascending=False
        )
    )

else:

    confusion_pairs = pd.DataFrame(
        columns=[
            "_actual_normalized",
            "_predicted_normalized",
            "count",
        ]
    )


confusion_pairs = confusion_pairs.rename(
    columns={
        "_actual_normalized": "actual",
        "_predicted_normalized": "predicted",
    }
)


confusion_pairs.to_csv(
    OUTPUT_DIR / "confusion_pairs.csv",
    index=False
)


print("\n" + "=" * 70)
print("TOP CONFUSION PAIRS")
print("=" * 70)

if len(confusion_pairs) > 0:

    print(
        confusion_pairs
        .head(20)
        .to_string(index=False)
    )

else:

    print("No incorrect predictions found.")


# ============================================================
# EARLY BLIGHT ERRORS
# ============================================================

early_blight = df[
    df["_actual_normalized"] == "Early Blight"
].copy()

early_blight_correct = early_blight[
    early_blight["_correct"]
]

early_blight_errors = early_blight[
    ~early_blight["_correct"]
].copy()


early_total = len(early_blight)

early_correct = len(early_blight_correct)

early_accuracy = (
    early_correct / early_total
    if early_total > 0
    else 0
)


print("\n" + "=" * 70)
print("EARLY BLIGHT ANALYSIS")
print("=" * 70)

print(f"Total Early Blight : {early_total}")
print(f"Correct            : {early_correct}")
print(f"Incorrect          : {len(early_blight_errors)}")
print(f"Recall             : {early_accuracy * 100:.2f}%")


if len(early_blight_errors) > 0:

    print("\nEarly Blight was predicted as:")

    early_confusion = (
        early_blight_errors
        .groupby("_predicted_normalized")
        .size()
        .reset_index(name="count")
        .sort_values(
            "count",
            ascending=False
        )
    )

    print(
        early_confusion.to_string(index=False)
    )

else:

    early_confusion = pd.DataFrame()


early_blight_errors.to_csv(
    OUTPUT_DIR / "early_blight_errors.csv",
    index=False
)


# ============================================================
# LATE BLIGHT ERRORS
# ============================================================

late_blight = df[
    df["_actual_normalized"] == "Late Blight"
].copy()

late_blight_correct = late_blight[
    late_blight["_correct"]
]

late_blight_errors = late_blight[
    ~late_blight["_correct"]
].copy()


late_total = len(late_blight)

late_correct = len(late_blight_correct)

late_accuracy = (
    late_correct / late_total
    if late_total > 0
    else 0
)


print("\n" + "=" * 70)
print("LATE BLIGHT ANALYSIS")
print("=" * 70)

print(f"Total Late Blight : {late_total}")
print(f"Correct           : {late_correct}")
print(f"Incorrect         : {len(late_blight_errors)}")
print(f"Recall            : {late_accuracy * 100:.2f}%")


if len(late_blight_errors) > 0:

    print("\nLate Blight was predicted as:")

    late_confusion = (
        late_blight_errors
        .groupby("_predicted_normalized")
        .size()
        .reset_index(name="count")
        .sort_values(
            "count",
            ascending=False
        )
    )

    print(
        late_confusion.to_string(index=False)
    )

else:

    late_confusion = pd.DataFrame()


late_blight_errors.to_csv(
    OUTPUT_DIR / "late_blight_errors.csv",
    index=False
)


# ============================================================
# HIGH-CONFIDENCE WRONG PREDICTIONS
# ============================================================

high_confidence_wrong = df[
    (~df["_correct"])
    & (df["_confidence"] >= 0.80)
].copy()


high_confidence_wrong = high_confidence_wrong.sort_values(
    "_confidence",
    ascending=False
)


print("\n" + "=" * 70)
print("HIGH-CONFIDENCE WRONG PREDICTIONS")
print("=" * 70)

if len(high_confidence_wrong) > 0:

    print(
        f"Wrong predictions with confidence >= 80%: "
        f"{len(high_confidence_wrong)}"
    )

    display_columns = []

    if image_col is not None:
        display_columns.append(image_col)

    display_columns.extend(
        [
            "_actual_normalized",
            "_predicted_normalized",
            "_confidence",
        ]
    )

    print(
        high_confidence_wrong[
            display_columns
        ]
        .head(20)
        .to_string(index=False)
    )

else:

    print(
        "No wrong predictions with confidence >= 80%."
    )


high_confidence_wrong.to_csv(
    OUTPUT_DIR / "high_confidence_wrong_predictions.csv",
    index=False
)


# ============================================================
# CONFIDENCE STATISTICS
# ============================================================

confidence_statistics = []

for class_name in [
    "Early Blight",
    "Late Blight",
    "Healthy",
]:

    class_data = df[
        df["_actual_normalized"] == class_name
    ]

    if len(class_data) == 0:
        continue

    correct_data = class_data[
        class_data["_correct"]
    ]

    wrong_data = class_data[
        ~class_data["_correct"]
    ]

    confidence_statistics.append(
        {
            "class": class_name,
            "total_images": len(class_data),
            "correct": len(correct_data),
            "incorrect": len(wrong_data),
            "accuracy_recall": (
                len(correct_data) / len(class_data)
            ),
            "mean_confidence": (
                class_data["_confidence"].mean()
            ),
            "correct_mean_confidence": (
                correct_data["_confidence"].mean()
                if len(correct_data) > 0
                else np.nan
            ),
            "wrong_mean_confidence": (
                wrong_data["_confidence"].mean()
                if len(wrong_data) > 0
                else np.nan
            ),
        }
    )


confidence_statistics_df = pd.DataFrame(
    confidence_statistics
)


confidence_statistics_df.to_csv(
    OUTPUT_DIR / "confidence_statistics.csv",
    index=False
)


print("\n" + "=" * 70)
print("CONFIDENCE STATISTICS")
print("=" * 70)

if len(confidence_statistics_df) > 0:

    print(
        confidence_statistics_df.to_string(
            index=False
        )
    )


# ============================================================
# SUMMARY JSON
# ============================================================

summary = {
    "input_file": str(INPUT_CSV),
    "total_images": int(len(df)),
    "correct_predictions": correct_count,
    "incorrect_predictions": incorrect_count,
    "overall_accuracy": float(accuracy),
    "overall_accuracy_percent": float(
        accuracy * 100
    ),
    "early_blight": {
        "total": int(early_total),
        "correct": int(early_correct),
        "incorrect": int(
            len(early_blight_errors)
        ),
        "recall": float(
            early_accuracy
        ),
        "recall_percent": float(
            early_accuracy * 100
        ),
    },
    "late_blight": {
        "total": int(late_total),
        "correct": int(late_correct),
        "incorrect": int(
            len(late_blight_errors)
        ),
        "recall": float(
            late_accuracy
        ),
        "recall_percent": float(
            late_accuracy * 100
        ),
    },
    "high_confidence_wrong_predictions": int(
        len(high_confidence_wrong)
    ),
}


summary_path = (
    OUTPUT_DIR
    / "error_analysis_summary.json"
)


with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("ERROR ANALYSIS COMPLETE")
print("=" * 70)

print("\nGenerated files:")

for file_path in sorted(
    OUTPUT_DIR.glob("*")
):

    if file_path.is_file():

        print(
            f"  ✓ {file_path.name}"
        )

print("\nOriginal model was NOT modified.")
print("Original real-world images were NOT modified.")
print("No training or fine-tuning was performed.")

print("\nNext step:")
print(
    "Send me the complete terminal output from this script."
)