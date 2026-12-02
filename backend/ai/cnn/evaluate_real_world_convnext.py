
"""
Real-World Potato Disease Evaluation
=====================================

Active model:
    ConvNeXt-Tiny Real-Image Adapted

Checkpoint:
    backend/ai/cnn/models/convnext_real_image_adapted/
    potato_convnext_tiny.pth

Purpose:
    Evaluate the existing adapted ConvNeXt-Tiny model
    against the real-world potato testing dataset.

Features:
    1. Uses existing PotatoCNNClassifier.
    2. Uses existing ConvNeXt preprocessing.
    3. Supports batch inference for faster evaluation.
    4. Evaluates all eight CNN classes.
    5. Calculates accuracy, precision, recall and F1-score.
    6. Generates a classification report.
    7. Generates a confusion matrix.
    8. Saves per-image predictions to CSV.
    9. Saves complete evaluation results to JSON.
    10. Does not modify the original testing dataset.

Run:
    python -m backend.ai.cnn.evaluate_real_world_convnext
"""

import csv
import json
import logging
from pathlib import Path

import numpy as np
import torch

from PIL import Image, ImageOps

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    f1_score,
)

from backend.ai.cnn.cnn_classifier import (
    PotatoCNNClassifier
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TEST_DATA_PATH = (
    PROJECT_ROOT / "data" / "testing_data_real"
)

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "real_world_cnn_convnext"
)

CSV_PATH = (
    RESULTS_DIR / "real_world_convnext_predictions.csv"
)

JSON_PATH = (
    RESULTS_DIR / "real_world_convnext_results.json"
)

CONFUSION_MATRIX_PATH = (
    RESULTS_DIR / "convnext_confusion_matrix.png"
)

BATCH_SIZE = 16

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

EXPECTED_MODEL_VERSION = "real_image_adapted"


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# REAL-WORLD FOLDER TO CNN CLASS MAPPING
# ============================================================

REAL_FOLDER_TO_CLASS = {

    "Potato Early Blight":
        "Potato___Early_blight",

    "Potato Healthy Leaves":
        "Potato___healthy",

    "Potato Initital Late Blight":
        "Potato___Late_blight",

    "Potato Late Blight":
        "Potato___Late_blight",
}


# ============================================================
# IMAGE DISCOVERY
# ============================================================

def collect_test_images(class_names):

    """
    Collect real-world test images and assign their
    corresponding ground-truth CNN class indices.
    """

    if not TEST_DATA_PATH.is_dir():

        raise FileNotFoundError(
            "Real-world testing dataset not found:\n"
            f"{TEST_DATA_PATH}"
        )

    class_to_index = {
        name: index
        for index, name in enumerate(class_names)
    }

    image_records = []

    actual_folders = sorted(
        path
        for path in TEST_DATA_PATH.iterdir()
        if path.is_dir()
    )

    if not actual_folders:

        raise RuntimeError(
            "No class folders found inside:\n"
            f"{TEST_DATA_PATH}"
        )

    print("\n" + "=" * 75)
    print("REAL-WORLD DATASET FOLDER MAPPING")
    print("=" * 75)

    for folder in actual_folders:

        folder_name = folder.name

        if folder_name not in REAL_FOLDER_TO_CLASS:

            logger.warning(
                "Skipping unmapped folder: %s",
                folder_name
            )

            continue

        true_class = REAL_FOLDER_TO_CLASS[folder_name]

        if true_class not in class_to_index:

            raise ValueError(
                "Dataset mapping refers to a class "
                "not present in the ConvNeXt model:\n"
                f"{true_class}"
            )

        true_index = class_to_index[true_class]

        folder_images = sorted(
            path
            for path in folder.rglob("*")
            if (
                path.is_file()
                and path.suffix.lower() in VALID_EXTENSIONS
            )
        )

        print(
            f"\n{folder_name:<35} "
            f"{len(folder_images):>5} images"
        )

        for image_path in folder_images:

            image_records.append({

                "image_path": image_path,

                "image_name": image_path.name,

                "source_folder": folder_name,

                "true_class": true_class,

                "true_index": true_index,

            })

    if not image_records:

        raise RuntimeError(
            "No valid mapped test images were found."
        )

    print("\nTotal real-world test images:", len(image_records))

    return image_records


# ============================================================
# IMAGE LOADING AND PREPROCESSING
# ============================================================

def load_preprocessed_image(image_path, inference):

    """
    Load one image and use the existing ConvNeXt
    preprocessing implementation.

    No EfficientNet or TensorFlow preprocessing is used.
    """

    try:

        with Image.open(image_path) as source:

            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

            image = image.copy()

        # Existing ConvNeXt preprocessing.
        # Returns a tensor with shape [1, C, H, W].

        tensor = inference.preprocess_image(image)

        if tensor.ndim != 4 or tensor.shape[0] != 1:

            raise ValueError(
                "Unexpected preprocessed image shape: "
                f"{tuple(tensor.shape)}"
            )

        return tensor

    except Exception as error:

        raise RuntimeError(
            f"Unable to process image: {image_path}\n"
            f"Reason: {error}"
        ) from error


# ============================================================
# BATCH PREDICTION
# ============================================================

def predict_batch(batch_tensors, inference):

    """
    Run batch predictions using the already-loaded
    ConvNeXt-Tiny PyTorch model.

    Uses the exact preprocessing pipeline from inference.py.
    """

    batch_tensor = torch.cat(
        batch_tensors,
        dim=0
    ).to(inference.device)

    with torch.inference_mode():

        logits = inference.model(batch_tensor)

        if logits.ndim != 2:

            raise RuntimeError(
                "Unexpected ConvNeXt output shape: "
                f"{tuple(logits.shape)}"
            )

        if logits.shape[1] != inference.num_classes:

            raise RuntimeError(
                "CNN output class count mismatch. "
                f"Expected {inference.num_classes}, "
                f"received {logits.shape[1]}."
            )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    probabilities = (
        probabilities
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    if not np.all(np.isfinite(probabilities)):

        raise RuntimeError(
            "ConvNeXt produced NaN or infinite scores."
        )

    row_sums = probabilities.sum(axis=1, keepdims=True)

    if np.any(row_sums <= 0):

        raise RuntimeError(
            "Invalid probability distribution returned by CNN."
        )

    probabilities = probabilities / row_sums

    return probabilities


# ============================================================
# RUN FULL DATASET EVALUATION
# ============================================================

def evaluate_dataset(classifier, image_records):

    """
    Evaluate all valid test images using ConvNeXt-Tiny.
    """

    inference = classifier.classifier

    class_names = inference.class_names

    y_true = []

    y_pred = []

    prediction_records = []

    failed_images = []

    total_images = len(image_records)

    print("\n" + "=" * 75)
    print("RUNNING CONVNEXT-TINY REAL-WORLD EVALUATION")
    print("=" * 75)

    print("Model architecture:", inference.model_name)

    print("Model version:", inference.model_version)

    print("Device:", inference.device)

    print("Batch size:", BATCH_SIZE)

    print("Total images:", total_images)

    print("-" * 75)

    for start in range(
        0,
        total_images,
        BATCH_SIZE
    ):

        batch_records = image_records[
            start:start + BATCH_SIZE
        ]

        batch_tensors = []

        valid_records = []

        for record in batch_records:

            try:

                tensor = load_preprocessed_image(
                    record["image_path"],
                    inference
                )

                batch_tensors.append(tensor)

                valid_records.append(record)

            except Exception as error:

                failed_images.append({

                    "image_path": str(record["image_path"]),

                    "error": str(error),

                })

                logger.warning(
                    "Skipping unreadable image: %s",
                    record["image_path"]
                )

        if not batch_tensors:

            continue

        # One forward pass for the complete batch.

        batch_probabilities = predict_batch(
            batch_tensors,
            inference
        )

        batch_predictions = np.argmax(
            batch_probabilities,
            axis=1
        )

        for index, record in enumerate(valid_records):

            probability_vector = batch_probabilities[index]

            predicted_index = int(
                batch_predictions[index]
            )

            predicted_class = class_names[predicted_index]

            true_index = int(record["true_index"])

            confidence = float(
                probability_vector[predicted_index] * 100.0
            )

            correct = (
                predicted_index == true_index
            )

            y_true.append(true_index)

            y_pred.append(predicted_index)

            prediction_records.append({

                "image_name": record["image_name"],

                "image_path": str(record["image_path"]),

                "source_folder": record["source_folder"],

                "true_label": record["true_class"],

                "predicted_label": predicted_class,

                "confidence": round(confidence, 2),

                "correct": bool(correct),

            })

        processed = min(
            start + len(batch_records),
            total_images
        )

        print(
            f"Processed {processed}/{total_images} "
            f"| Valid predictions: {len(y_pred)} "
            f"| Failed images: {len(failed_images)}"
        )

    if not y_true:

        raise RuntimeError(
            "No images were successfully evaluated."
        )

    y_true = np.asarray(y_true, dtype=np.int64)

    y_pred = np.asarray(y_pred, dtype=np.int64)

    return (
        y_true,
        y_pred,
        prediction_records,
        failed_images,
    )


# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, class_names):

    """
    Calculate overall and per-class evaluation metrics.
    """

    labels = np.arange(len(class_names))

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0
    )

    class_precision, class_recall, class_f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    per_class_results = {}

    for index, class_name in enumerate(class_names):

        total = int(support[index])

        correct = int(cm[index, index])

        incorrect = total - correct

        class_accuracy = (
            (correct / total) * 100
            if total > 0
            else 0.0
        )

        per_class_results[class_name] = {

            "test_images": total,

            "correct": correct,

            "incorrect": incorrect,

            "accuracy": round(class_accuracy, 2),

            "precision": round(
                float(class_precision[index]) * 100,
                2
            ),

            "recall": round(
                float(class_recall[index]) * 100,
                2
            ),

            "f1_score": round(
                float(class_f1[index]) * 100,
                2
            ),

        }

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        zero_division=0
    )

    metrics = {

        "total_images": int(len(y_true)),

        "correct": int(np.sum(y_true == y_pred)),

        "incorrect": int(np.sum(y_true != y_pred)),

        "accuracy": round(float(accuracy) * 100, 2),

        "precision": round(float(precision) * 100, 2),

        "recall": round(float(recall) * 100, 2),

        "f1_score": round(float(f1) * 100, 2),

        "per_class": per_class_results,

        "confusion_matrix": cm,

        "classification_report": report,

    }

    return metrics


# ============================================================
# SOURCE FOLDER RESULTS
# ============================================================

def calculate_folder_results(prediction_records):

    folder_results = {}

    for folder_name, mapped_class in REAL_FOLDER_TO_CLASS.items():

        records = [
            record
            for record in prediction_records
            if record["source_folder"] == folder_name
        ]

        if not records:

            continue

        total = len(records)

        correct = sum(
            1
            for record in records
            if record["correct"]
        )

        folder_results[folder_name] = {

            "mapped_class": mapped_class,

            "total_images": total,

            "correct": correct,

            "incorrect": total - correct,

            "accuracy": round(
                (correct / total) * 100,
                2
            ),

        }

    return folder_results


# ============================================================
# PRINT EVALUATION RESULTS
# ============================================================

def print_results(metrics, class_names):

    print("\n" + "=" * 75)
    print("OVERALL REAL-WORLD CONVNEXT RESULTS")
    print("=" * 75)

    print(
        f"\nTotal Images : {metrics['total_images']}"
    )

    print(
        f"Correct      : {metrics['correct']}"
    )

    print(
        f"Incorrect    : {metrics['incorrect']}"
    )

    print(
        f"\nAccuracy     : {metrics['accuracy']:.2f}%"
    )

    print(
        f"Precision    : {metrics['precision']:.2f}%"
    )

    print(
        f"Recall       : {metrics['recall']:.2f}%"
    )

    print(
        f"F1 Score     : {metrics['f1_score']:.2f}%"
    )

    print("\n" + "=" * 75)
    print("CLASSIFICATION REPORT")
    print("=" * 75)

    print(metrics["classification_report"])

    print("\n" + "=" * 75)
    print("CONFUSION MATRIX")
    print("=" * 75)

    print("\nRows = Actual classes")

    print("Columns = Predicted classes\n")

    print(metrics["confusion_matrix"])

    print("\n" + "=" * 75)
    print("PER-CLASS RESULTS")
    print("=" * 75)

    for class_name in class_names:

        result = metrics["per_class"][class_name]

        print(
            f"\n{class_name:<30}"
            f"Accuracy: {result['accuracy']:>7.2f}%"
            f" | Precision: {result['precision']:>7.2f}%"
            f" | Recall: {result['recall']:>7.2f}%"
            f" | F1: {result['f1_score']:>7.2f}%"
            f" | Images: {result['test_images']}"
        )


# ============================================================
# SAVE CSV RESULTS
# ============================================================

def save_csv(prediction_records):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [

        "image_name",

        "image_path",

        "source_folder",

        "true_label",

        "predicted_label",

        "confidence",

        "correct",

    ]

    with CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(prediction_records)

    print("\nCSV saved:", CSV_PATH)


# ============================================================
# SAVE CONFUSION MATRIX IMAGE
# ============================================================

def save_confusion_matrix(cm, class_names):

    try:

        import matplotlib.pyplot as plt

        import seaborn as sns

    except ImportError:

        logger.warning(
            "Matplotlib or Seaborn is unavailable. "
            "Confusion matrix PNG will not be generated."
        )

        return None

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.figure(
        figsize=(13, 10)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted Label")

    plt.ylabel("Actual Label")

    plt.title(
        "ConvNeXt-Tiny - Real-World Test Confusion Matrix"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        CONFUSION_MATRIX_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "\nConfusion matrix saved:",
        CONFUSION_MATRIX_PATH
    )

    return str(CONFUSION_MATRIX_PATH)


# ============================================================
# SAVE JSON RESULTS
# ============================================================

def save_json(
    classifier,
    metrics,
    folder_results,
    failed_images,
    confusion_matrix_image
):

    inference = classifier.classifier

    results = {

        "model": {

            "architecture": inference.model_name,

            "version": inference.model_version,

            "checkpoint": str(
                PROJECT_ROOT
                / "backend"
                / "ai"
                / "cnn"
                / "models"
                / "convnext_real_image_adapted"
                / "potato_convnext_tiny.pth"
            ),

            "device": str(inference.device),

            "num_classes": inference.num_classes,

            "class_names": inference.class_names,

        },

        "test_dataset": str(TEST_DATA_PATH),

        "overall": {

            "total_images": metrics["total_images"],

            "correct": metrics["correct"],

            "incorrect": metrics["incorrect"],

            "accuracy": metrics["accuracy"],

            "precision": metrics["precision"],

            "recall": metrics["recall"],

            "f1_score": metrics["f1_score"],

        },

        "per_class": metrics["per_class"],

        "per_folder": folder_results,

        "classification_report": (
            metrics["classification_report"]
        ),

        "confusion_matrix": (
            metrics["confusion_matrix"].tolist()
        ),

        "confusion_matrix_image": confusion_matrix_image,

        "failed_image_count": len(failed_images),

        "failed_images": failed_images,

        "preprocessing": {

            "implementation": "Existing ConvNeXtInference.preprocess_image",

            "interpolation": "BICUBIC",

            "input_size": list(inference.input_size),

            "batch_size": BATCH_SIZE,

        },

        "notes": [

            "The active model is real-image-adapted ConvNeXt-Tiny.",

            "The original test dataset was not modified.",

            "No training or fine-tuning was performed.",

            "Softmax confidence scores are not calibrated probabilities.",

            "Only the four configured real-world dataset folders were evaluated.",

        ],

    }

    with JSON_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nJSON saved:", JSON_PATH)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 75)

    print("POTATO REAL-WORLD CONVNEXT-TINY EVALUATION")

    print("=" * 75)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. Initialize the existing CNN classifier.
    # --------------------------------------------------------

    classifier = PotatoCNNClassifier()

    inference = classifier.classifier

    # --------------------------------------------------------
    # 2. Validate active model.
    # --------------------------------------------------------

    if inference.model_version != EXPECTED_MODEL_VERSION:

        raise RuntimeError(
            "Incorrect CNN model version.\n"
            f"Expected: {EXPECTED_MODEL_VERSION}\n"
            f"Received: {inference.model_version}"
        )

    if inference.model_name != "convnext_tiny":

        raise RuntimeError(
            "Expected ConvNeXt-Tiny but received:\n"
            f"{inference.model_name}"
        )

    if inference.num_classes != 8:

        raise RuntimeError(
            "Expected exactly 8 CNN classes, "
            f"received {inference.num_classes}."
        )

    print("\nActive CNN verified successfully.")

    print("Architecture:", inference.model_name)

    print("Version:", inference.model_version)

    print("Checkpoint:", inference.model_dir if hasattr(inference, "model_dir") else "See inference initialization log")

    # --------------------------------------------------------
    # 3. Collect dataset images.
    # --------------------------------------------------------

    image_records = collect_test_images(
        inference.class_names
    )

    # --------------------------------------------------------
    # 4. Evaluate dataset.
    # --------------------------------------------------------

    (
        y_true,
        y_pred,
        prediction_records,
        failed_images,
    ) = evaluate_dataset(
        classifier,
        image_records
    )

    # --------------------------------------------------------
    # 5. Calculate metrics.
    # --------------------------------------------------------

    metrics = calculate_metrics(
        y_true,
        y_pred,
        inference.class_names
    )

    # --------------------------------------------------------
    # 6. Display results.
    # --------------------------------------------------------

    print_results(
        metrics,
        inference.class_names
    )

    # --------------------------------------------------------
    # 7. Calculate folder-wise metrics.
    # --------------------------------------------------------

    folder_results = calculate_folder_results(
        prediction_records
    )

    print("\n" + "=" * 75)
    print("REAL-WORLD FOLDER RESULTS")
    print("=" * 75)

    for folder_name, result in folder_results.items():

        print(f"\n{folder_name}")

        print(
            "Mapped class:",
            result["mapped_class"]
        )

        print(
            "Images:",
            result["total_images"]
        )

        print(
            "Accuracy:",
            f"{result['accuracy']:.2f}%"
        )

    # --------------------------------------------------------
    # 8. Save CSV.
    # --------------------------------------------------------

    save_csv(
        prediction_records
    )

    # --------------------------------------------------------
    # 9. Save confusion matrix.
    # --------------------------------------------------------

    confusion_matrix_image = save_confusion_matrix(
        metrics["confusion_matrix"],
        inference.class_names
    )

    # --------------------------------------------------------
    # 10. Save JSON.
    # --------------------------------------------------------

    save_json(
        classifier,
        metrics,
        folder_results,
        failed_images,
        confusion_matrix_image
    )

    # --------------------------------------------------------
    # 11. Final summary.
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("CONVNEXT-TINY REAL-WORLD EVALUATION COMPLETE")

    print("=" * 75)

    print("\nModel:", inference.model_name)

    print("Version:", inference.model_version)

    print("Successfully evaluated:", len(y_true))

    print("Failed images:", len(failed_images))

    print("Accuracy:", f"{metrics['accuracy']:.2f}%")

    print("\nResults directory:")

    print(RESULTS_DIR)

    print("\nOriginal testing_data_real folders were NOT modified.")

    print("No model training or fine-tuning was performed.")

    print("=" * 75)


# ============================================================
# EXECUTION GUARD
# ============================================================

if __name__ == "__main__":

    main()
