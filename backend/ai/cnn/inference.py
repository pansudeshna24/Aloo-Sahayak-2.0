
"""
Adaptive ConvNeXt-Tiny Inference
Potato Disease Detection and Management System

Active model:
    ConvNeXt-Tiny Real-Image Adapted

Checkpoint:
    models/convnext_real_image_adapted/potato_convnext_tiny.pth

Returns:
    prediction          Top-1 class label
    confidence          Top-1 softmax score as percentage (NOT calibrated)
    all_scores          Rounded percentage scores for display
    probabilities       Full-precision probabilities; sum to approximately 1
    top_predictions     Top-3 predictions
    top_2               Top-2 predictions
    model_name
    model_version
    num_classes

Important:
    Softmax scores are model scores, not calibrated real-world
    probabilities. Do not treat them as diagnostic certainty.

Preprocessing:
    Resize with BICUBIC interpolation to match the
    adapted ConvNeXt-Tiny notebook evaluation transform.
"""

from pathlib import Path
import json
import math

import numpy as np
import torch
import timm

from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode


# ============================================================
# PATH CONFIGURATION
# ============================================================

CURRENT_DIR = Path(__file__).resolve().parent

MODEL_DIR = (
    CURRENT_DIR
    / "models"
    / "convnext_real_image_adapted"
)

CHECKPOINT_PATH = MODEL_DIR / "potato_convnext_tiny.pth"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


# ============================================================
# EXPECTED CNN CLASSES
# Keep this order aligned with the training class_to_idx.
# ============================================================

EXPECTED_CLASS_NAMES = [
    "Black Scurf",
    "Blackleg",
    "Common Scab",
    "Dry Rot",
    "Pink Rot",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]

EXPECTED_NUM_CLASSES = len(EXPECTED_CLASS_NAMES)

MODEL_VERSION = "real_image_adapted"


# ============================================================
# MODEL INFERENCE
# ============================================================

class ConvNeXtInference:

    def __init__(self):

        print("\n" + "=" * 65)
        print("INITIALIZING REAL-IMAGE-ADAPTED CONVNEXT-TINY")
        print("=" * 65)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self._validate_model_files()

        self.metadata = self._load_metadata()

        checkpoint = self._load_checkpoint()

        state_dict = self._extract_state_dict(checkpoint)

        self.model_name = self._get_model_architecture(checkpoint)

        self.class_names = self._get_class_names(checkpoint)

        self.num_classes = len(self.class_names)

        self.input_size, mean, std = (
            self._get_preprocessing_config()
        )

        # ----------------------------------------------------
        # IMAGE PREPROCESSING
        # IMPORTANT:
        # BICUBIC matches the notebook's evaluation transform.
        # ----------------------------------------------------

        self.transform = transforms.Compose([

            transforms.Resize(
                self.input_size,
                interpolation=InterpolationMode.BICUBIC
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=mean,
                std=std
            ),

        ])

        # ----------------------------------------------------
        # BUILD AND LOAD ADAPTED MODEL
        # ----------------------------------------------------

        self.model = self._build_and_load_model(
            state_dict=state_dict
        )

        self.model.to(self.device)

        self.model.eval()

        self.model_version = MODEL_VERSION

        print("\n" + "=" * 65)
        print("ADAPTED CONVNEXT LOADED SUCCESSFULLY")
        print("=" * 65)

        print("Architecture :", self.model_name)
        print("Version      :", self.model_version)
        print("Classes      :", self.class_names)
        print("Input size   :", self.input_size)
        print("Interpolation: BICUBIC")
        print("Device       :", self.device)
        print("Checkpoint   :", CHECKPOINT_PATH)

        print("=" * 65)

    # ========================================================
    # VALIDATION AND LOADING
    # ========================================================

    @staticmethod
    def _validate_model_files():

        if not CHECKPOINT_PATH.is_file():

            raise FileNotFoundError(
                "Adapted ConvNeXt checkpoint not found:\n"
                f"{CHECKPOINT_PATH}"
            )

        if not METADATA_PATH.is_file():

            raise FileNotFoundError(
                "Adapted ConvNeXt metadata not found:\n"
                f"{METADATA_PATH}"
            )

    # --------------------------------------------------------

    def _load_metadata(self):

        try:

            with METADATA_PATH.open(
                "r",
                encoding="utf-8"
            ) as file:

                metadata = json.load(file)

        except json.JSONDecodeError as error:

            raise ValueError(
                f"Invalid JSON in model metadata: {METADATA_PATH}"
            ) from error

        if not isinstance(metadata, dict):

            raise ValueError(
                "Model metadata must contain a JSON object."
            )

        return metadata

    # --------------------------------------------------------

    @staticmethod
    def _load_checkpoint_file():

        try:

            return torch.load(
                CHECKPOINT_PATH,
                map_location="cpu",
                weights_only=True,
            )

        except TypeError:

            # Compatibility with PyTorch versions
            # that do not support weights_only.

            return torch.load(
                CHECKPOINT_PATH,
                map_location="cpu",
            )

    # --------------------------------------------------------

    def _load_checkpoint(self):

        print("\nLoading adapted checkpoint...")

        checkpoint = self._load_checkpoint_file()

        if not isinstance(checkpoint, dict):

            raise ValueError(
                "Invalid checkpoint: expected a dictionary."
            )

        return checkpoint

    # --------------------------------------------------------

    @staticmethod
    def _extract_state_dict(checkpoint):

        state_dict = None

        for key in (
            "state_dict",
            "model_state_dict",
            "model"
        ):

            candidate = checkpoint.get(key)

            if isinstance(candidate, dict) and candidate:

                if all(
                    torch.is_tensor(value)
                    for value in candidate.values()
                ):

                    state_dict = candidate

                    break

        # Some training scripts save a raw state_dict.

        if state_dict is None and checkpoint:

            if all(
                torch.is_tensor(value)
                for value in checkpoint.values()
            ):

                state_dict = checkpoint

        if state_dict is None:

            raise ValueError(
                "Could not locate model weights. Expected "
                "'state_dict', 'model_state_dict', 'model', "
                "or a raw state dictionary."
            )

        return state_dict

    # --------------------------------------------------------

    def _get_model_architecture(self, checkpoint):

        model_name = (

            checkpoint.get("model_name")

            or checkpoint.get("architecture")

            or self.metadata.get("model_name")

            or self.metadata.get("architecture")

        )

        if (
            not isinstance(model_name, str)
            or not model_name.strip()
        ):

            raise ValueError(
                "Model architecture is missing from "
                "checkpoint and metadata."
            )

        metadata_model = (

            self.metadata.get("model_name")

            or self.metadata.get("architecture")

        )

        if metadata_model and metadata_model != model_name:

            raise ValueError(
                "Model architecture mismatch: "
                f"checkpoint={model_name}, "
                f"metadata={metadata_model}"
            )

        return model_name.strip()

    # --------------------------------------------------------

    def _get_class_names(self, checkpoint):

        checkpoint_classes = checkpoint.get("class_names")

        metadata_classes = self.metadata.get("class_names")

        if checkpoint_classes is not None:

            class_names = list(checkpoint_classes)

        elif metadata_classes is not None:

            class_names = list(metadata_classes)

        else:

            raise ValueError(
                "Class names are missing from checkpoint and metadata."
            )

        if len(class_names) != EXPECTED_NUM_CLASSES:

            raise ValueError(
                f"Expected {EXPECTED_NUM_CLASSES} classes, "
                f"but checkpoint contains {len(class_names)}."
            )

        if not all(
            isinstance(name, str) and name.strip()
            for name in class_names
        ):

            raise ValueError(
                "Every CNN class name must be a non-empty string."
            )

        if len(set(class_names)) != len(class_names):

            raise ValueError(
                "Duplicate CNN class names detected."
            )

        if (
            metadata_classes is not None
            and list(metadata_classes) != class_names
        ):

            raise ValueError(
                "Class ordering differs between checkpoint and metadata."
            )

        if set(class_names) != set(EXPECTED_CLASS_NAMES):

            missing = sorted(
                set(EXPECTED_CLASS_NAMES) - set(class_names)
            )

            unexpected = sorted(
                set(class_names) - set(EXPECTED_CLASS_NAMES)
            )

            raise ValueError(
                "CNN class mapping does not match the configured "
                "project classes. "
                f"Missing={missing}; unexpected={unexpected}"
            )

        # Preserve checkpoint ordering.
        # Never reorder weights and labels here.

        return class_names

    # --------------------------------------------------------

    def _get_preprocessing_config(self):

        input_size = self.metadata.get(
            "input_size",
            [224, 224]
        )

        if isinstance(input_size, int):

            input_size = [
                input_size,
                input_size
            ]

        if (
            not isinstance(input_size, (list, tuple))
            or len(input_size) != 2
        ):

            raise ValueError(
                "Metadata input_size must be an integer "
                "or a pair [height, width]."
            )

        try:

            input_size = tuple(
                int(value)
                for value in input_size
            )

        except (TypeError, ValueError) as error:

            raise ValueError(
                "Invalid values in metadata input_size."
            ) from error

        if any(value <= 0 for value in input_size):

            raise ValueError(
                "Both input dimensions must be positive."
            )

        normalization = (
            self.metadata.get("normalization") or {}
        )

        if not isinstance(normalization, dict):

            raise ValueError(
                "Metadata normalization must be a dictionary."
            )

        mean = normalization.get(
            "mean",
            [0.485, 0.456, 0.406]
        )

        std = normalization.get(
            "std",
            [0.229, 0.224, 0.225]
        )

        if (
            not isinstance(mean, (list, tuple))
            or not isinstance(std, (list, tuple))
            or len(mean) != 3
            or len(std) != 3
        ):

            raise ValueError(
                "RGB mean and std must each contain three values."
            )

        mean = [
            float(value)
            for value in mean
        ]

        std = [
            float(value)
            for value in std
        ]

        if not all(
            math.isfinite(value)
            for value in mean + std
        ):

            raise ValueError(
                "Normalization values must be finite."
            )

        if any(value <= 0 for value in std):

            raise ValueError(
                "Normalization standard deviations must be positive."
            )

        return input_size, mean, std

    # ========================================================
    # MODEL BUILDING
    # ========================================================

    def _build_and_load_model(self, state_dict):

        print(
            "\nBuilding architecture:",
            self.model_name
        )

        model = timm.create_model(
            self.model_name,
            pretrained=False,
            num_classes=self.num_classes,
        )

        cleaned_state_dict = {}

        for key, value in state_dict.items():

            new_key = (
                key[7:]
                if key.startswith("module.")
                else key
            )

            if new_key in cleaned_state_dict:

                raise ValueError(
                    "Duplicate state-dictionary key "
                    f"after prefix cleanup: {new_key}"
                )

            cleaned_state_dict[new_key] = value

        try:

            model.load_state_dict(
                cleaned_state_dict,
                strict=True
            )

        except RuntimeError as error:

            raise RuntimeError(
                "Adapted ConvNeXt checkpoint is incompatible "
                "with the configured architecture. "
                "Check architecture and checkpoint.\n"
                f"Original error: {error}"
            ) from error

        return model

    # ========================================================
    # IMAGE PREPROCESSING
    # ========================================================

    def preprocess_image(self, image):

        # ----------------------------------------------------
        # IMAGE PATH INPUT
        # ----------------------------------------------------

        if isinstance(image, (str, Path)):

            image_path = Path(image)

            if not image_path.is_file():

                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )

            with Image.open(image_path) as source:

                image = (
                    ImageOps
                    .exif_transpose(source)
                    .convert("RGB")
                    .copy()
                )

        # ----------------------------------------------------
        # NUMPY ARRAY INPUT
        # ----------------------------------------------------

        elif isinstance(image, np.ndarray):

            if image.size == 0:

                raise ValueError(
                    "Input image array is empty."
                )

            if image.dtype != np.uint8:

                image = np.clip(
                    image,
                    0,
                    255
                ).astype(np.uint8)

            image = Image.fromarray(image)

            image = (
                ImageOps
                .exif_transpose(image)
                .convert("RGB")
            )

        # ----------------------------------------------------
        # PIL IMAGE INPUT
        # ----------------------------------------------------

        elif isinstance(image, Image.Image):

            image = (
                ImageOps
                .exif_transpose(image)
                .convert("RGB")
            )

        else:

            raise TypeError(
                "Input must be a PIL image, "
                "NumPy array, or image file path."
            )

        if image.width <= 0 or image.height <= 0:

            raise ValueError(
                "Input image has invalid dimensions."
            )

        # Apply BICUBIC resize, tensor conversion
        # and ImageNet normalization.

        tensor = self.transform(image)

        tensor = tensor.unsqueeze(0)

        return tensor.to(self.device)

    # ========================================================
    # IMAGE PREDICTION
    # ========================================================

    def predict(self, image):

        processed_image = self.preprocess_image(image)

        with torch.inference_mode():

            logits = self.model(processed_image)

            if (
                logits.ndim != 2
                or logits.shape[0] != 1
            ):

                raise RuntimeError(
                    "Unexpected model output shape: "
                    f"{tuple(logits.shape)}"
                )

            if logits.shape[1] != self.num_classes:

                raise RuntimeError(
                    f"Model returned {logits.shape[1]} outputs, "
                    f"but {self.num_classes} classes are configured."
                )

            probability_tensor = torch.softmax(
                logits,
                dim=1
            )[0]

        raw_probabilities_array = (

            probability_tensor
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)

        )

        if not np.all(
            np.isfinite(raw_probabilities_array)
        ):

            raise RuntimeError(
                "Model produced NaN or infinite probabilities."
            )

        probability_sum = float(
            raw_probabilities_array.sum()
        )

        if probability_sum <= 0:

            raise RuntimeError(
                "Model produced an invalid probability distribution."
            )

        # Normalize in full precision.
        # Never calculate probabilities from rounded display scores.

        raw_probabilities_array = (
            raw_probabilities_array / probability_sum
        )

        predicted_idx = int(
            np.argmax(raw_probabilities_array)
        )

        predicted_class = self.class_names[
            predicted_idx
        ]

        confidence = float(
            raw_probabilities_array[predicted_idx] * 100.0
        )

        # ----------------------------------------------------
        # FULL-PRECISION PROBABILITIES
        # Used by downstream reconciliation services.
        # ----------------------------------------------------

        raw_probabilities = {

            self.class_names[index]: float(
                raw_probabilities_array[index]
            )

            for index in range(self.num_classes)

        }

        # ----------------------------------------------------
        # ROUNDED DISPLAY SCORES
        # ----------------------------------------------------

        all_scores = {

            self.class_names[index]: round(
                float(raw_probabilities_array[index]) * 100.0,
                2
            )

            for index in range(self.num_classes)

        }

        # ----------------------------------------------------
        # TOP THREE PREDICTIONS
        # ----------------------------------------------------

        top_indices = np.argsort(
            raw_probabilities_array
        )[::-1][:3]

        top_predictions = [

            {
                "disease": self.class_names[int(index)],

                "confidence": round(
                    float(
                        raw_probabilities_array[int(index)]
                    ) * 100.0,
                    2
                ),

                "probability": float(
                    raw_probabilities_array[int(index)]
                ),

            }

            for index in top_indices

        ]

        # ----------------------------------------------------
        # FINAL RESULT
        # Existing response keys are preserved.
        # ----------------------------------------------------

        result = {

            "prediction": predicted_class,

            "confidence": round(
                confidence,
                2
            ),

            "confidence_type": (
                "softmax_score_not_calibrated"
            ),

            "all_scores": all_scores,

            "probabilities": raw_probabilities,

            "top_predictions": top_predictions,

            "top_2": top_predictions[:2],

            "model_name": self.model_name,

            "model_version": self.model_version,

            "num_classes": self.num_classes,

        }

        return result
