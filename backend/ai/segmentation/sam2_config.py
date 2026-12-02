from pathlib import Path


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]


# ============================================================
# SAM 2 MODEL
# ============================================================

SAM2_MODEL_NAME = "sam2.1_hiera_small"


SAM2_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "sam2"
    / "sam2.1_hiera_small.pt"
)


SAM2_MODEL_CONFIG = (
    "configs/sam2.1/sam2.1_hiera_s.yaml"
)


# ============================================================
# DEVICE
# ============================================================

SAM2_DEVICE = None


# ============================================================
# SEGMENTATION SETTINGS
# ============================================================

SAM2_MULTIMASK_OUTPUT = True


# ============================================================
# DATA DIRECTORIES
# ============================================================

SAM2_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "sam2"
)


SAM2_MASK_DIR = (
    SAM2_DATA_DIR
    / "masks"
)


SAM2_SEGMENTED_DIR = (
    SAM2_DATA_DIR
    / "segmented"
)


SAM2_METADATA_DIR = (
    SAM2_DATA_DIR
    / "metadata"
)