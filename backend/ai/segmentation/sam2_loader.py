"""
SAM 2 model loader for the Potato Disease Helper project.

Responsibilities:
    1. Validate the SAM 2 checkpoint.
    2. Select CPU/GPU automatically.
    3. Load the pretrained SAM 2.1 model.
    4. Create and return SAM2ImagePredictor.

This module does NOT:
    - generate prompts
    - perform segmentation
    - modify images
    - run CNN classification
    - run CLIP
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


logger = logging.getLogger(__name__)


class SAM2ModelLoader:
    """
    Loads the pretrained SAM 2.1 image segmentation model.

    Parameters
    ----------
    checkpoint_path : str or Path
        Path to the SAM 2.1 checkpoint (.pt).

    model_config : str
        SAM 2 configuration name/path.

    device : str, optional
        Device to use:
            - "cuda"
            - "cpu"

        If None, CUDA is used when available; otherwise CPU.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        model_config: str,
        device: Optional[str] = None,
    ) -> None:

        self.checkpoint_path = Path(
            checkpoint_path
        )

        self.model_config = model_config

        # ----------------------------------------------------
        # Device selection
        # ----------------------------------------------------

        if device is None:

            if torch.cuda.is_available():
                self.device = "cuda"

            else:
                self.device = "cpu"

        else:

            self.device = device

        # ----------------------------------------------------
        # Internal model references
        # ----------------------------------------------------

        self.model = None

        self.predictor = None

    # ========================================================
    # CHECKPOINT VALIDATION
    # ========================================================

    def _validate_checkpoint(self) -> None:
        """
        Validate that the SAM 2 checkpoint exists and is not empty.
        """

        if not self.checkpoint_path.exists():

            raise FileNotFoundError(
                "\n"
                "SAM 2 checkpoint not found.\n\n"
                f"Expected location:\n"
                f"{self.checkpoint_path}\n\n"
                "Please download the SAM 2.1 checkpoint "
                "and place it at the expected location."
            )

        if not self.checkpoint_path.is_file():

            raise ValueError(
                "\n"
                "SAM 2 checkpoint path is not a file.\n\n"
                f"Path:\n"
                f"{self.checkpoint_path}"
            )

        if self.checkpoint_path.stat().st_size == 0:

            raise ValueError(
                "\n"
                "SAM 2 checkpoint file is empty.\n\n"
                f"Path:\n"
                f"{self.checkpoint_path}"
            )

    # ========================================================
    # LOAD SAM 2
    # ========================================================

    def load(self) -> SAM2ImagePredictor:
        """
        Load SAM 2 and create the image predictor.

        Returns
        -------
        SAM2ImagePredictor
            Predictor used for static image segmentation.
        """

        # ----------------------------------------------------
        # Avoid loading the model more than once
        # ----------------------------------------------------

        if self.predictor is not None:

            logger.info(
                "SAM 2 predictor is already loaded."
            )

            return self.predictor

        # ----------------------------------------------------
        # Validate checkpoint
        # ----------------------------------------------------

        self._validate_checkpoint()

        logger.info(
            "Initializing SAM 2.1..."
        )

        logger.info(
            "SAM 2 configuration: %s",
            self.model_config
        )

        logger.info(
            "SAM 2 checkpoint: %s",
            self.checkpoint_path
        )

        logger.info(
            "SAM 2 device: %s",
            self.device
        )

        # ----------------------------------------------------
        # Build SAM 2 model
        # ----------------------------------------------------

        try:

            self.model = build_sam2(
                config_file=self.model_config,
                ckpt_path=str(
                    self.checkpoint_path
                ),
                device=self.device,
            )

        except Exception as exc:

            logger.exception(
                "Failed to load SAM 2 model."
            )

            raise RuntimeError(
                "SAM 2 model initialization failed."
            ) from exc

        # ----------------------------------------------------
        # Create image predictor
        # ----------------------------------------------------

        try:

            self.predictor = SAM2ImagePredictor(
                self.model
            )

        except Exception as exc:

            logger.exception(
                "Failed to create SAM 2 image predictor."
            )

            # Release model if predictor creation fails.
            self.model = None

            raise RuntimeError(
                "SAM 2 image predictor initialization failed."
            ) from exc

        logger.info(
            "SAM 2.1 image predictor loaded successfully."
        )

        return self.predictor

    # ========================================================
    # GET PREDICTOR
    # ========================================================

    def get_predictor(self) -> SAM2ImagePredictor:
        """
        Return the SAM 2 image predictor.

        If SAM 2 has not been loaded yet, it is loaded automatically.
        """

        if self.predictor is None:

            return self.load()

        return self.predictor

    # ========================================================
    # STATUS
    # ========================================================

    def is_loaded(self) -> bool:
        """
        Return True if SAM 2 has already been loaded.
        """

        return self.predictor is not None

    # ========================================================
    # DEVICE
    # ========================================================

    def get_device(self) -> str:
        """
        Return the device currently selected for SAM 2.
        """

        return self.device

    # ========================================================
    # MODEL
    # ========================================================

    def get_model(self):
        """
        Return the underlying SAM 2 model.

        This is mainly useful for debugging or advanced
        fine-tuning later.
        """

        if self.model is None:

            self.load()

        return self.model