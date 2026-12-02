from pathlib import Path
import shutil


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

ORIGINAL_DIR = PROJECT_ROOT / "data" / "image_reference_index"

REALWORLD_TRAIN_DIR = (
    PROJECT_ROOT
    / "data"
    / "real_world_finetune"
    / "adaptation_train"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "real_world_finetune"
    / "combined_train"
)


# ============================================================
# SETTINGS
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# CLASS NAME NORMALIZATION
# ============================================================

CLASS_MAP = {
    "Potato___Early_blight": "Potato___Early_blight",
    "Potato___Late_blight": "Potato___Late_blight",
    "Potato___healthy": "Potato___healthy",

    "Early Blight": "Potato___Early_blight",
    "Late Blight": "Potato___Late_blight",
    "Healthy": "Potato___healthy",
}


# ============================================================
# HELPERS
# ============================================================

def get_images(folder):
    if not folder.exists():
        return []

    return [
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]


def copy_images(source_dir, destination_dir, prefix):
    """
    Copy images while preserving the originals.
    """

    destination_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    images = get_images(source_dir)

    copied = 0

    for index, image_path in enumerate(images):

        new_name = (
            f"{prefix}_{index:06d}"
            f"{image_path.suffix.lower()}"
        )

        destination = destination_dir / new_name

        shutil.copy2(
            image_path,
            destination
        )

        copied += 1

    return copied


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("BUILDING COMBINED FINE-TUNING DATASET")
    print("=" * 70)

    print(f"\nOriginal dataset:")
    print(ORIGINAL_DIR)

    print(f"\nReal-world adaptation dataset:")
    print(REALWORLD_TRAIN_DIR)

    print(f"\nOutput:")
    print(OUTPUT_DIR)

    if not ORIGINAL_DIR.exists():
        raise FileNotFoundError(
            f"Original dataset not found:\n{ORIGINAL_DIR}"
        )

    if not REALWORLD_TRAIN_DIR.exists():
        raise FileNotFoundError(
            f"Real-world adaptation dataset not found:\n"
            f"{REALWORLD_TRAIN_DIR}"
        )

    # Create output
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # ORIGINAL DATASET
    # ========================================================

    print("\n" + "=" * 70)
    print("COPYING ORIGINAL 8-CLASS DATA")
    print("=" * 70)

    original_classes = [
        p
        for p in ORIGINAL_DIR.iterdir()
        if p.is_dir()
    ]

    total_original = 0

    for class_dir in sorted(original_classes):

        class_name = class_dir.name

        images = get_images(class_dir)

        if len(images) == 0:
            continue

        output_class = OUTPUT_DIR / class_name

        count = copy_images(
            class_dir,
            output_class,
            prefix="original"
        )

        total_original += count

        print(
            f"{class_name}: {count}"
        )

    # ========================================================
    # REAL-WORLD DATA
    # ========================================================

    print("\n" + "=" * 70)
    print("COPYING REAL-WORLD ADAPTATION DATA")
    print("=" * 70)

    total_realworld = 0

    for class_dir in sorted(
        REALWORLD_TRAIN_DIR.iterdir()
    ):

        if not class_dir.is_dir():
            continue

        source_class = class_dir.name

        target_class = CLASS_MAP.get(
            source_class,
            source_class
        )

        images = get_images(class_dir)

        if len(images) == 0:
            continue

        output_class = OUTPUT_DIR / target_class

        count = copy_images(
            class_dir,
            output_class,
            prefix="realworld"
        )

        total_realworld += count

        print(
            f"{source_class}"
            f" -> {target_class}: {count}"
        )

    # ========================================================
    # FINAL COUNTS
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL COMBINED DATASET")
    print("=" * 70)

    total = 0

    for class_dir in sorted(
        OUTPUT_DIR.iterdir()
    ):

        if not class_dir.is_dir():
            continue

        count = len(
            get_images(class_dir)
        )

        total += count

        print(
            f"{class_dir.name}: {count}"
        )

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(
        f"Original images copied   : {total_original}"
    )

    print(
        f"Real-world images copied : {total_realworld}"
    )

    print(
        f"Total combined images    : {total}"
    )

    print("\nOriginal dataset was NOT modified.")
    print("Real-world adaptation_train was NOT modified.")
    print("Only copies were created.")

    print("\nCombined dataset created successfully.")


if __name__ == "__main__":
    main()