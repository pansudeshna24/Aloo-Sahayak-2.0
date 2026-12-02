"""
Real-world domain adaptation for Potato Disease EfficientNetB0.

Baseline:
    backend/ai/cnn/models/potato_efficientnet.keras

Training data:
    data/real_world_finetune/combined_train

Validation:
    data/real_world_finetune/adaptation_val

Output:
    backend/ai/cnn/models/potato_efficientnet_realworld_ft.keras

IMPORTANT:
    untouched_test is NEVER used during training.
"""

from pathlib import Path
import json

import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

BASELINE_MODEL_PATH = (
    PROJECT_ROOT
    / "backend"
    / "ai"
    / "cnn"
    / "models"
    / "potato_efficientnet.keras"
)

OUTPUT_MODEL_PATH = (
    PROJECT_ROOT
    / "backend"
    / "ai"
    / "cnn"
    / "models"
    / "potato_efficientnet_realworld_ft.keras"
)

TRAIN_DIR = (
    PROJECT_ROOT
    / "data"
    / "real_world_finetune"
    / "combined_train"
)

VAL_DIR = (
    PROJECT_ROOT
    / "data"
    / "real_world_finetune"
    / "adaptation_val"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "real_world_cnn"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# TRAINING PARAMETERS
# ============================================================

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 16

SEED = 42

STAGE1_EPOCHS = 12

STAGE2_EPOCHS = 20

STAGE1_LR = 1e-4

STAGE2_LR = 1e-5

# Number of EfficientNetB0 layers from the end to unfreeze
UNFREEZE_LAST_LAYERS = 30


# ============================================================
# GPU / CPU
# ============================================================

print("=" * 70)
print("REAL-WORLD EFFICIENTNETB0 FINE-TUNING")
print("=" * 70)

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("\nGPU detected:")
    for gpu in gpus:
        print(gpu)
else:
    print(
        "\nWARNING: No TensorFlow GPU detected."
    )
    print(
        "Training will run on CPU."
    )


# ============================================================
# LOAD DATASETS
# ============================================================

print("\n" + "=" * 70)
print("LOADING DATASETS")
print("=" * 70)

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="int",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    labels="inferred",
    label_mode="int",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)


class_names = train_ds.class_names

print("\nClass names:")
for index, name in enumerate(class_names):
    print(f"{index}: {name}")

NUM_CLASSES = len(class_names)

if NUM_CLASSES != 8:
    raise ValueError(
        f"Expected 8 classes, found {NUM_CLASSES}: "
        f"{class_names}"
    )


# ============================================================
# OPTIMIZE DATA PIPELINE
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(
    AUTOTUNE
)

val_ds = val_ds.prefetch(
    AUTOTUNE
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

print("\n" + "=" * 70)
print("CALCULATING CLASS WEIGHTS")
print("=" * 70)

class_counts = np.zeros(
    NUM_CLASSES,
    dtype=np.int64
)

for _, labels in train_ds:

    labels_np = labels.numpy()

    for label in labels_np:

        class_counts[label] += 1


print("\nTraining counts:")

for index, count in enumerate(
    class_counts
):

    print(
        f"{index}: "
        f"{class_names[index]} = {count}"
    )


class_indices = np.repeat(
    np.arange(NUM_CLASSES),
    class_counts
)

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=class_indices,
)

class_weights = {
    int(index): float(weight)
    for index, weight in enumerate(
        class_weights_array
    )
}


print("\nClass weights:")

for index, weight in class_weights.items():

    print(
        f"{class_names[index]}: "
        f"{weight:.4f}"
    )


# ============================================================
# DATA AUGMENTATION
# ============================================================

print("\n" + "=" * 70)
print("CREATING DATA AUGMENTATION")
print("=" * 70)

augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip(
            mode="horizontal"
        ),

        tf.keras.layers.RandomRotation(
            factor=0.08
        ),

        tf.keras.layers.RandomZoom(
            height_factor=0.10,
            width_factor=0.10
        ),

        tf.keras.layers.RandomTranslation(
            height_factor=0.05,
            width_factor=0.05
        ),

        tf.keras.layers.RandomContrast(
            factor=0.10
        ),

        tf.keras.layers.RandomBrightness(
            factor=0.10
        ),
    ],
    name="real_world_augmentation"
)


# ============================================================
# LOAD BASELINE MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING BASELINE MODEL")
print("=" * 70)

if not BASELINE_MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Baseline model not found:\n"
        f"{BASELINE_MODEL_PATH}"
    )


model = tf.keras.models.load_model(
    BASELINE_MODEL_PATH
)

print(
    f"\nLoaded:\n{BASELINE_MODEL_PATH}"
)

print(
    f"Input shape : {model.input_shape}"
)

print(
    f"Output shape: {model.output_shape}"
)


# ============================================================
# VERIFY OUTPUT
# ============================================================

if model.output_shape[-1] != 8:

    raise ValueError(
        "Baseline model does not have "
        "8 output classes."
    )


# ============================================================
# CREATE NEW MODEL WITH AUGMENTATION
# ============================================================

inputs = tf.keras.Input(
    shape=(224, 224, 3),
    name="input_image"
)

x = augmentation(inputs)

x = model(x)

adapted_model = tf.keras.Model(
    inputs=inputs,
    outputs=x,
    name="potato_efficientnet_realworld"
)


# ============================================================
# FIND EFFICIENTNET BACKBONE
# ============================================================

try:

    backbone = adapted_model.get_layer(
        "functional_1"
    )

except ValueError:

    backbone = None

    for layer in adapted_model.layers:

        if (
            isinstance(
                layer,
                tf.keras.Model
            )
            and
            "efficientnet" in layer.name.lower()
        ):

            backbone = layer
            break


# ============================================================
# DIRECTLY FIND BACKBONE INSIDE ORIGINAL MODEL
# ============================================================

if backbone is None:

    try:

        backbone = model.get_layer(
            "efficientnetb0"
        )

    except ValueError:

        pass


if backbone is None:

    raise ValueError(
        "Could not locate EfficientNetB0 "
        "backbone."
    )


print(
    f"\nBackbone found: {backbone.name}"
)


# ============================================================
# STAGE 1
# ============================================================

print("\n" + "=" * 70)
print("STAGE 1 - CLASSIFICATION HEAD")
print("=" * 70)

# Freeze entire original model first
for layer in model.layers:

    layer.trainable = False


# Classification layers from original model
for layer in model.layers:

    if layer.name in [
        "global_average_pooling2d",
        "dense",
        "dropout",
        "dense_1",
    ]:

        layer.trainable = True


# Compile Stage 1
adapted_model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=STAGE1_LR
    ),
    loss="sparse_categorical_crossentropy",
    metrics=[
        "accuracy"
    ],
)


print(
    "\nStage 1 trainable parameters:"
)

print(
    sum(
        np.prod(v.shape)
        for v in adapted_model.trainable_weights
    )
)


# ============================================================
# CALLBACKS
# ============================================================

stage1_callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1,
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=1e-7,
        verbose=1,
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(
            RESULTS_DIR
            / "stage1_best.weights.h5"
        ),
        monitor="val_accuracy",
        save_best_only=True,
        save_weights_only=True,
        verbose=1,
    ),
]


# ============================================================
# TRAIN STAGE 1
# ============================================================

print("\nStarting Stage 1 training...")

history_stage1 = adapted_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE1_EPOCHS,
    class_weight=class_weights,
    callbacks=stage1_callbacks,
)


# ============================================================
# STAGE 2
# ============================================================

print("\n" + "=" * 70)
print("STAGE 2 - FINE-TUNE UPPER EFFICIENTNETB0")
print("=" * 70)


# First freeze everything
for layer in model.layers:

    layer.trainable = False


# Locate backbone inside original model
backbone = model.get_layer(
    "efficientnetb0"
)


# Unfreeze only last N backbone layers
backbone_layers = backbone.layers

number_of_layers = len(
    backbone_layers
)

start_index = max(
    0,
    number_of_layers - UNFREEZE_LAST_LAYERS
)


for index, layer in enumerate(
    backbone_layers
):

    if index >= start_index:

        # Keep BatchNorm frozen
        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization
        ):

            layer.trainable = False

        else:

            layer.trainable = True


# Classification head stays trainable
for layer in model.layers:

    if layer.name in [
        "global_average_pooling2d",
        "dense",
        "dropout",
        "dense_1",
    ]:

        layer.trainable = True


# Compile Stage 2
adapted_model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=STAGE2_LR
    ),
    loss="sparse_categorical_crossentropy",
    metrics=[
        "accuracy"
    ],
)


print(
    f"\nTotal EfficientNetB0 layers: "
    f"{number_of_layers}"
)

print(
    f"Unfreezing from layer index: "
    f"{start_index}"
)

print(
    "\nStage 2 trainable parameters:"
)

print(
    sum(
        np.prod(v.shape)
        for v in adapted_model.trainable_weights
    )
)


# ============================================================
# STAGE 2 CALLBACKS
# ============================================================

stage2_callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=1e-8,
        verbose=1,
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(
            RESULTS_DIR
            / "stage2_best.weights.h5"
        ),
        monitor="val_accuracy",
        save_best_only=True,
        save_weights_only=True,
        verbose=1,
    ),
]


# ============================================================
# TRAIN STAGE 2
# ============================================================

print("\nStarting Stage 2 training...")

history_stage2 = adapted_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=STAGE2_EPOCHS,
    class_weight=class_weights,
    callbacks=stage2_callbacks,
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

print("\n" + "=" * 70)
print("SAVING FINE-TUNED MODEL")
print("=" * 70)

adapted_model.save(
    OUTPUT_MODEL_PATH
)

print(
    f"\nFine-tuned model saved to:\n"
    f"{OUTPUT_MODEL_PATH}"
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history = {
    "stage1": {
        key: [
            float(value)
            for value in values
        ]
        for key, values
        in history_stage1.history.items()
    },

    "stage2": {
        key: [
            float(value)
            for value in values
        ]
        for key, values
        in history_stage2.history.items()
    },

    "class_names": class_names,

    "class_weights": class_weights,

    "stage1_learning_rate": STAGE1_LR,

    "stage2_learning_rate": STAGE2_LR,

    "unfreeze_last_layers": UNFREEZE_LAST_LAYERS,
}


history_path = (
    RESULTS_DIR
    / "realworld_finetune_history.json"
)


with open(
    history_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        history,
        f,
        indent=4
    )


print(
    f"Training history saved to:\n"
    f"{history_path}"
)


print("\n" + "=" * 70)
print("FINE-TUNING COMPLETE")
print("=" * 70)

print(
    "\nOriginal model preserved:"
)

print(
    BASELINE_MODEL_PATH
)

print(
    "\nNew model:"
)

print(
    OUTPUT_MODEL_PATH
)

print(
    "\nIMPORTANT:"
)

print(
    "untouched_test was NOT used during training."
)