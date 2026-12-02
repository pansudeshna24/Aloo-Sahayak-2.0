
import os
from pathlib import Path

# backend/ directory
BACKEND_DIR = Path(__file__).resolve().parents[3]

MODEL_DIR = (
    BACKEND_DIR
    / "model_weights"
    / "potato_segmentation"
)

PHENOBENCH_CHECKPOINT = (
    MODEL_DIR / "phenobench" / "best_map.pt"
)

PLANTSEG_CHECKPOINT = (
    MODEL_DIR / "plantseg" / "best_disease_map.pt"
)

DEVICE = os.getenv(
    "SEGMENTATION_DEVICE",
    "cuda" if __import__("torch").cuda.is_available() else "cpu"
)

# Enable only after both model adapters are configured.
SEGMENTATION_ENABLED = (
    os.getenv("POTATO_SEGMENTATION_ENABLED", "false").lower()
    == "true"
)

# Minimum confidence for a predicted mask.
MASK_THRESHOLD = float(
    os.getenv("SEGMENTATION_MASK_THRESHOLD", "0.50")
)

# Minimum lesion area to retain.
MIN_LESION_PIXELS = int(
    os.getenv("MIN_LESION_PIXELS", "5")
)

# Both model adapters must use this output convention:
# Leaf prediction: binary leaf mask (H, W)
# Lesion prediction: binary lesion mask (H, W)
