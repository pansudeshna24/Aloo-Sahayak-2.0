import os
import csv
import json
import numpy as np
import tensorflow as tf

from PIL import Image

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ============================================================
# CONFIGURATION
# ============================================================

TEST_DATA_PATH = "data/testing_data_real"

MODEL_PATH = (
    "backend/ai/cnn/models/potato_efficientnet.keras"
)

IMG_SIZE = (224, 224)

BATCH_SIZE = 32

RESULTS_DIR = "results/real_world_cnn"

# ============================================================
# TRAINED MODEL CLASS NAMES
# ============================================================
#
# IMPORTANT:
# These MUST remain in the same order used during training.
#
# Your EfficientNetB0 has 8 output classes.
# ============================================================

CLASS_NAMES = [
    "Black Scurf",
    "Blackleg",
    "Common Scab",
    "Dry Rot",
    "Pink Rot",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]

CLASS_TO_INDEX = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}

# ============================================================
# REAL-WORLD FOLDER → TRAINED MODEL CLASS MAPPING
# ============================================================

REAL_FOLDER_TO_CLASS = {

    "Potato Early Blight":
        "Potato___Early_blight",

    "Potato Healthy Leaves":
        "Potato___healthy",

    "Potato Initital Late Blight":
        "Potato___Late_blight",

    "Potato Late Blight":
        "Potato___Late_blight"
}

# ============================================================
# VALID IMAGE EXTENSIONS
# ============================================================

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
}

# ============================================================
# CREATE RESULTS DIRECTORY
# ============================================================

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

# ============================================================
# HEADER
# ============================================================

print("\n" + "=" * 80)
print("       POTATO CNN REAL-WORLD DATASET EVALUATION")
print("=" * 80)

print("\nTest Dataset:")
print(
    os.path.abspath(TEST_DATA_PATH)
)

print("\nTrained Model:")
print(
    os.path.abspath(MODEL_PATH)
)

# ============================================================
# CHECK PATHS
# ============================================================

if not os.path.exists(TEST_DATA_PATH):

    raise FileNotFoundError(
        f"\nERROR: Test dataset not found:\n"
        f"{os.path.abspath(TEST_DATA_PATH)}"
    )


if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"\nERROR: Model not found:\n"
        f"{os.path.abspath(MODEL_PATH)}"
    )

# ============================================================
# LOAD MODEL
# ============================================================

print("\n" + "-" * 80)
print("LOADING TRAINED MODEL")
print("-" * 80)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("\nModel loaded successfully.")

print(
    f"Model input shape : {model.input_shape}"
)

print(
    f"Model output shape: {model.output_shape}"
)

# ============================================================
# VALIDATE MODEL OUTPUT
# ============================================================

if model.output_shape[-1] != len(CLASS_NAMES):

    raise ValueError(
        "\nMODEL CLASS COUNT MISMATCH!\n"
        f"Model outputs: {model.output_shape[-1]}\n"
        f"CLASS_NAMES: {len(CLASS_NAMES)}"
    )

# ============================================================
# SHOW CLASS MAPPING
# ============================================================

print("\n" + "-" * 80)
print("CLASS MAPPING")
print("-" * 80)

for folder_name, model_class in REAL_FOLDER_TO_CLASS.items():

    print(
        f"\n{folder_name}"
        f"\n    ↓"
        f"\n{model_class}"
    )

# ============================================================
# FIND TEST FOLDERS
# ============================================================

print("\n" + "-" * 80)
print("CHECKING TEST DATA")
print("-" * 80)

actual_folders = []

for item in sorted(
    os.listdir(TEST_DATA_PATH)
):

    folder_path = os.path.join(
        TEST_DATA_PATH,
        item
    )

    if os.path.isdir(folder_path):

        actual_folders.append(item)

print(
    f"\nFound {len(actual_folders)} folders:"
)

for folder in actual_folders:

    print(
        f"  - {folder}"
    )

# ============================================================
# CHECK EXPECTED FOLDERS
# ============================================================

for folder in actual_folders:

    if folder not in REAL_FOLDER_TO_CLASS:

        print(
            "\nWARNING:"
        )

        print(
            f"Unknown folder detected: {folder}"
        )

        print(
            "This folder will be skipped."
        )

# ============================================================
# COLLECT IMAGE PATHS + LABELS
# ============================================================

image_records = []

print("\n" + "-" * 80)
print("COLLECTING REAL-WORLD IMAGES")
print("-" * 80)

for folder_name in sorted(actual_folders):

    if folder_name not in REAL_FOLDER_TO_CLASS:

        continue

    folder_path = os.path.join(
        TEST_DATA_PATH,
        folder_name
    )

    true_class = REAL_FOLDER_TO_CLASS[
        folder_name
    ]

    true_index = CLASS_TO_INDEX[
        true_class
    ]

    files = sorted(
        os.listdir(folder_path)
    )

    folder_count = 0

    for filename in files:

        extension = os.path.splitext(
            filename
        )[1].lower()

        if extension not in VALID_EXTENSIONS:

            continue

        image_path = os.path.join(
            folder_path,
            filename
        )

        image_records.append({

            "image_path": image_path,

            "image_name": filename,

            "source_folder": folder_name,

            "true_class": true_class,

            "true_index": true_index
        })

        folder_count += 1

    print(
        f"\n{folder_name:<35}"
        f"{folder_count:>5} images"
    )

# ============================================================
# TOTAL IMAGE COUNT
# ============================================================

total_images = len(image_records)

print(
    f"\nTotal real-world test images: "
    f"{total_images}"
)

if total_images == 0:

    raise RuntimeError(
        "\nNo valid images found in testing_data_real."
    )

# ============================================================
# IMAGE PREPROCESSING FUNCTION
# ============================================================

def preprocess_image(image_path):

    image = Image.open(
        image_path
    ).convert("RGB")

    image = image.resize(
        IMG_SIZE
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # IMPORTANT:
    # Same preprocessing used during CNN training
    image_array = (
        tf.keras.applications.efficientnet
        .preprocess_input(
            image_array
        )
    )

    return image_array


# ============================================================
# RUN PREDICTIONS
# ============================================================

print("\n" + "-" * 80)
print("RUNNING EFFICIENTNETB0 PREDICTIONS")
print("-" * 80)

y_true = []
y_pred = []

prediction_records = []

# ============================================================
# BATCH PROCESSING
# ============================================================

for start in range(
    0,
    total_images,
    BATCH_SIZE
):

    batch_records = image_records[
        start:start + BATCH_SIZE
    ]

    batch_images = []

    valid_batch_records = []

    for record in batch_records:

        try:

            image = preprocess_image(
                record["image_path"]
            )

            batch_images.append(
                image
            )

            valid_batch_records.append(
                record
            )

        except Exception as e:

            print(
                "\nERROR loading image:"
            )

            print(
                record["image_path"]
            )

            print(
                str(e)
            )

    if not batch_images:

        continue

    batch_array = np.stack(
        batch_images
    )

    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    batch_predictions = model.predict(
        batch_array,
        verbose=0
    )

    batch_pred_indices = np.argmax(
        batch_predictions,
        axis=1
    )

    # ========================================================
    # STORE RESULTS
    # ========================================================

    for i, record in enumerate(
        valid_batch_records
    ):

        prediction_vector = (
            batch_predictions[i]
        )

        predicted_index = int(
            batch_pred_indices[i]
        )

        predicted_class = (
            CLASS_NAMES[
                predicted_index
            ]
        )

        confidence = float(
            prediction_vector[
                predicted_index
            ] * 100
        )

        true_index = int(
            record["true_index"]
        )

        correct = (
            predicted_index ==
            true_index
        )

        y_true.append(
            true_index
        )

        y_pred.append(
            predicted_index
        )

        prediction_records.append({

            "image_name":
                record["image_name"],

            "image_path":
                record["image_path"],

            "source_folder":
                record["source_folder"],

            "true_label":
                record["true_class"],

            "predicted_label":
                predicted_class,

            "confidence":
                round(
                    confidence,
                    2
                ),

            "correct":
                correct
        })

    processed_count = min(
        start + BATCH_SIZE,
        total_images
    )

    print(
        f"Processed "
        f"{processed_count}/{total_images}"
    )

# ============================================================
# CONVERT TO NUMPY
# ============================================================

y_true = np.array(
    y_true
)

y_pred = np.array(
    y_pred
)

# ============================================================
# OVERALL METRICS
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    labels=np.arange(
        len(CLASS_NAMES)
    ),
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    labels=np.arange(
        len(CLASS_NAMES)
    ),
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    labels=np.arange(
        len(CLASS_NAMES)
    ),
    average="weighted",
    zero_division=0
)

# ============================================================
# OVERALL RESULTS
# ============================================================

print("\n" + "=" * 80)
print("OVERALL REAL-WORLD RESULTS")
print("=" * 80)

print(
    f"\nTotal Images : {len(y_true)}"
)

print(
    f"Correct      : "
    f"{np.sum(y_true == y_pred)}"
)

print(
    f"Incorrect    : "
    f"{np.sum(y_true != y_pred)}"
)

print(
    f"\nAccuracy     : "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Precision    : "
    f"{precision * 100:.2f}%"
)

print(
    f"Recall       : "
    f"{recall * 100:.2f}%"
)

print(
    f"F1 Score     : "
    f"{f1 * 100:.2f}%"
)

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 80)
print("CLASSIFICATION REPORT")
print("=" * 80)

report = classification_report(

    y_true,

    y_pred,

    labels=np.arange(
        len(CLASS_NAMES)
    ),

    target_names=CLASS_NAMES,

    zero_division=0
)

print("\n")
print(report)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_true,

    y_pred,

    labels=np.arange(
        len(CLASS_NAMES)
    )
)

print("\n" + "=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)

print(
    "\nRows = Actual"
)

print(
    "Columns = Predicted\n"
)

print(
    cm
)

# ============================================================
# PER-CLASS RESULTS
# ============================================================

print("\n" + "=" * 80)
print("PER-CLASS RESULTS")
print("=" * 80)

per_class_results = {}

for index, class_name in enumerate(
    CLASS_NAMES
):

    total = int(
        np.sum(
            y_true == index
        )
    )

    correct = int(
        np.sum(
            (y_true == index)
            &
            (y_pred == index)
        )
    )

    incorrect = (
        total - correct
    )

    if total > 0:

        class_accuracy = (
            correct /
            total
        ) * 100

    else:

        class_accuracy = 0.0

    per_class_results[
        class_name
    ] = {

        "test_images":
            total,

        "correct":
            correct,

        "incorrect":
            incorrect,

        "accuracy":
            round(
                class_accuracy,
                2
            )
    }

    print(
        f"{class_name:<30}"
        f"{correct:>4}/"
        f"{total:<4}"
        f"  "
        f"{class_accuracy:>7.2f}%"
    )

# ============================================================
# SOURCE-FOLDER RESULTS
# ============================================================

print("\n" + "=" * 80)
print("REAL-WORLD FOLDER RESULTS")
print("=" * 80)

folder_results = {}

for folder_name in REAL_FOLDER_TO_CLASS:

    records = [
        r
        for r in prediction_records
        if r["source_folder"]
        == folder_name
    ]

    if not records:

        continue

    correct = sum(
        1
        for r in records
        if r["correct"]
    )

    total = len(
        records
    )

    folder_accuracy = (
        correct / total
    ) * 100

    folder_results[
        folder_name
    ] = {

        "mapped_class":
            REAL_FOLDER_TO_CLASS[
                folder_name
            ],

        "total_images":
            total,

        "correct":
            correct,

        "incorrect":
            total - correct,

        "accuracy":
            round(
                folder_accuracy,
                2
            )
    }

    print(
        f"\n{folder_name}"
    )

    print(
        f"Mapped class: "
        f"{REAL_FOLDER_TO_CLASS[folder_name]}"
    )

    print(
        f"Accuracy: "
        f"{folder_accuracy:.2f}%"
    )

# ============================================================
# SAVE CSV
# ============================================================

CSV_PATH = os.path.join(
    RESULTS_DIR,
    "real_world_image_predictions.csv"
)

with open(
    CSV_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(

        f,

        fieldnames=[

            "image_name",

            "image_path",

            "source_folder",

            "true_label",

            "predicted_label",

            "confidence",

            "correct"
        ]
    )

    writer.writeheader()

    writer.writerows(
        prediction_records
    )

print(
    f"\nPer-image predictions saved to:"
    f"\n{CSV_PATH}"
)

# ============================================================
# SAVE JSON RESULTS
# ============================================================

JSON_PATH = os.path.join(
    RESULTS_DIR,
    "real_world_test_results.json"
)

results = {

    "model":
        MODEL_PATH,

    "test_dataset":
        os.path.abspath(
            TEST_DATA_PATH
        ),

    "total_images":
        int(len(y_true)),

    "overall": {

        "accuracy":
            round(
                accuracy * 100,
                2
            ),

        "precision":
            round(
                precision * 100,
                2
            ),

        "recall":
            round(
                recall * 100,
                2
            ),

        "f1_score":
            round(
                f1 * 100,
                2
            )
    },

    "model_classes":
        CLASS_NAMES,

    "folder_mapping":
        REAL_FOLDER_TO_CLASS,

    "per_class":
        per_class_results,

    "per_folder":
        folder_results,

    "confusion_matrix":
        cm.tolist()
}

with open(
    JSON_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4,
        ensure_ascii=False
    )

print(
    f"\nComplete results saved to:"
    f"\n{JSON_PATH}"
)

# ============================================================
# OPTIONAL CONFUSION MATRIX IMAGE
# ============================================================

try:

    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(
        figsize=(12, 10)
    )

    sns.heatmap(

        cm,

        annot=True,

        fmt="d",

        cmap="Blues",

        xticklabels=CLASS_NAMES,

        yticklabels=CLASS_NAMES
    )

    plt.xlabel(
        "Predicted Label"
    )

    plt.ylabel(
        "True Label"
    )

    plt.title(
        "EfficientNetB0 - Real-World Test Confusion Matrix"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.yticks(
        rotation=0
    )

    plt.tight_layout()

    CM_PATH = os.path.join(
        RESULTS_DIR,
        "confusion_matrix.png"
    )

    plt.savefig(
        CM_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"\nConfusion matrix saved to:"
        f"\n{CM_PATH}"
    )

except ImportError:

    print(
        "\nmatplotlib/seaborn not installed."
    )

    print(
        "Skipping confusion matrix PNG."
    )

# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 80)
print("REAL-WORLD CNN EVALUATION COMPLETE")
print("=" * 80)

print(
    "\nYour original testing_data_real folders were NOT modified."
)

print(
    "\nThe trained EfficientNetB0 model was only evaluated."
)

print(
    "\nNo retraining or fine-tuning was performed."
)