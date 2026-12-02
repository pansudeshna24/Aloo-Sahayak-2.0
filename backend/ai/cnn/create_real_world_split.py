import random
import shutil
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

SOURCE_DIR = Path(
    "data/testing_data_real"
)

OUTPUT_DIR = Path(
    "data/real_world_finetune"
)

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

# ============================================================
# CHECK RATIOS
# ============================================================

assert abs(
    TRAIN_RATIO +
    VAL_RATIO +
    TEST_RATIO - 1.0
) < 1e-6

random.seed(SEED)

# ============================================================
# ORIGINAL FOLDER → CNN CLASS
# ============================================================

FOLDER_TO_CLASS = {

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
# OUTPUT SPLITS
# ============================================================

SPLITS = [
    "adaptation_train",
    "adaptation_val",
    "untouched_test"
]

# ============================================================
# CREATE FOLDERS AUTOMATICALLY
# ============================================================

for split in SPLITS:

    for class_name in set(
        FOLDER_TO_CLASS.values()
    ):

        folder = (
            OUTPUT_DIR /
            split /
            class_name
        )

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

# ============================================================
# COPY FUNCTION
# ============================================================

def copy_images(
    files,
    destination
):

    for index, source_file in enumerate(files):

        # Prefix ensures duplicate filenames
        # don't overwrite each other.

        new_name = (
            f"{index:06d}_"
            f"{source_file.name}"
        )

        shutil.copy2(
            source_file,
            destination / new_name
        )

# ============================================================
# PROCESS DATA
# ============================================================

print()
print("=" * 80)
print("REAL-WORLD DATASET SPLITTING")
print("=" * 80)

print()
print(
    f"Source: {SOURCE_DIR}"
)

print(
    f"Output: {OUTPUT_DIR}"
)

print(
    "\nSplit:"
)

print(
    f"Train      : {TRAIN_RATIO * 100:.0f}%"
)

print(
    f"Validation : {VAL_RATIO * 100:.0f}%"
)

print(
    f"Test       : {TEST_RATIO * 100:.0f}%"
)

print(
    f"Random seed: {SEED}"
)

# ============================================================
# PROCESS EACH ORIGINAL FOLDER
# ============================================================

for source_folder, class_name in FOLDER_TO_CLASS.items():

    source_path = (
        SOURCE_DIR /
        source_folder
    )

    if not source_path.exists():

        print()
        print(
            "WARNING: Folder not found:"
        )

        print(source_path)

        continue

    files = [
        file
        for file in source_path.iterdir()
        if file.is_file()
        and file.suffix.lower()
        in VALID_EXTENSIONS
    ]

    # Randomize
    random.shuffle(files)

    total = len(files)

    # --------------------------------------------------------
    # Calculate split boundaries
    # --------------------------------------------------------

    train_end = int(
        total * TRAIN_RATIO
    )

    val_end = (
        train_end +
        int(total * VAL_RATIO)
    )

    train_files = files[
        :train_end
    ]

    val_files = files[
        train_end:val_end
    ]

    test_files = files[
        val_end:
    ]

    # --------------------------------------------------------
    # Destination folders
    # --------------------------------------------------------

    train_destination = (
        OUTPUT_DIR /
        "adaptation_train" /
        class_name
    )

    val_destination = (
        OUTPUT_DIR /
        "adaptation_val" /
        class_name
    )

    test_destination = (
        OUTPUT_DIR /
        "untouched_test" /
        class_name
    )

    # --------------------------------------------------------
    # Copy
    # --------------------------------------------------------

    copy_images(
        train_files,
        train_destination
    )

    copy_images(
        val_files,
        val_destination
    )

    copy_images(
        test_files,
        test_destination
    )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    print()
    print(
        f"{source_folder}"
    )

    print(
        f"  CNN class : {class_name}"
    )

    print(
        f"  Total     : {total}"
    )

    print(
        f"  Train     : {len(train_files)}"
    )

    print(
        f"  Validation: {len(val_files)}"
    )

    print(
        f"  Test      : {len(test_files)}"
    )

# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 80)
print("SPLIT COMPLETE")
print("=" * 80)

print()
print(
    "Original dataset was NOT modified."
)

print()
print(
    "New dataset:"
)

print(
    OUTPUT_DIR
)

print()
print(
    "IMPORTANT:"
)

print(
    "untouched_test must not be used for training."
)

print()