# =========================================================
# Stable CLIP Disease Analyzer (Improved)
# =========================================================

import os
import json
import numpy as np
from typing import List, Dict
from PIL import Image
import time

from backend.ai.core.logging_utils import setup_logger, log_timing
from backend.ai.cnn.cnn_classifier import PotatoCNNClassifier


logger = setup_logger('image_analyzer')

# =========================================================
# PATHS
# =========================================================

# FIX: this file lives at backend/ai/clip/image_analyzer.py.
# Two ".." only walks up to the "backend" folder itself
# (clip -> ai -> backend), not the true project root one level
# above it. That silently pointed CLIP_INDEX_PATH/CLIP_METADATA_PATH
# at backend/data/image_reference_index instead of the real
# data/image_reference_index at the project root — which is why
# the reference index was never found even once it existed.
# Three ".." is correct: clip -> ai -> backend -> project root.
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)

REFERENCE_IMAGES_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "image_reference_index"
)

CLIP_INDEX_PATH = os.path.join(
    REFERENCE_IMAGES_DIR,
    "clip_reference_index.faiss"
)

CLIP_METADATA_PATH = os.path.join(
    REFERENCE_IMAGES_DIR,
    "clip_reference_metadata.json"
)

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# =========================================================
# DISEASE PROMPTS
# =========================================================

DISEASE_TEXT_PROMPTS = {

    "Potato___Late_blight": [
        "Potato leaf infected with late blight showing dark lesions",
        "Potato plant with Phytophthora infestans infection",
    ],

    "Potato___Early_blight": [
        "Potato leaf with concentric ring brown lesions",
        "Potato infected with Alternaria solani",
    ],

    "Potato___healthy": [
        "Healthy green potato plant",
        "Healthy potato leaf without disease",
    ],

    "Dry Rot": [
        "Potato tuber infected with dry rot disease",
        "Dry rotting potato tuber",
    ],

    "Pink Rot": [
        "Potato tuber affected by pink rot",
        "Pink rot disease in potato tuber",
    ],

    "Black Scurf": [
        "Potato tuber infected with black scurf",
        "Black fungal crust on potato tuber",
    ],

    "Blackleg": [
        "Potato stem affected by blackleg disease",
        "Blackleg symptoms in potato plant",
    ],

    "Common Scab": [
        "Potato tuber with common scab disease",
        "Rough scab lesions on potato",
    ],
}

DISPLAY_NAMES = {

    "Potato___Late_blight": "Late Blight",
    "Potato___Early_blight": "Early Blight",
    "Potato___healthy": "Healthy",

    "Dry Rot": "Dry Rot",
    "Pink Rot": "Pink Rot",
    "Black Scurf": "Black Scurf",
    "Blackleg": "Blackleg",
    "Common Scab": "Common Scab",
}


# =========================================


# =========================================

class CLIPDiseaseAnalyzer:

    def __init__(self, load_faiss_index=True):

        import torch
        from transformers import CLIPProcessor, CLIPModel

        logger.info("Initializing CLIPDiseaseAnalyzer...")

        self.torch = torch

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        # =====================================
        # LOAD CNN CLASSIFIER
        # =====================================

        self.cnn_classifier = PotatoCNNClassifier()

        # =====================================
        # LOAD CLIP MODEL
        # =====================================

        self.model = CLIPModel.from_pretrained(
            CLIP_MODEL_NAME
        ).to(self.device)

        self.processor = CLIPProcessor.from_pretrained(
            CLIP_MODEL_NAME
        )

        self.model.eval()

        self.disease_names = list(
            DISEASE_TEXT_PROMPTS.keys()
        )

        # =====================================================
        # ENCODE TEXT PROMPTS
        # =====================================================

        self.disease_text_embeddings = (
            self._encode_disease_prompts()
        )

        self.ref_index = None
        self.ref_metadata = []

        if load_faiss_index:
            self._load_reference_index()

        logger.info(
            "CLIPDiseaseAnalyzer initialized successfully"
        )
    
    # =====================================================
    # ENCODE DISEASE TEXT PROMPTS
    # =====================================================

    def _encode_disease_prompts(self):

        all_embeddings = []

        for disease in self.disease_names:

            prompts = DISEASE_TEXT_PROMPTS[disease]

            inputs = self.processor(
                text=prompts,
                return_tensors="pt",
                padding=True
            )

            inputs = {
                k: v.to(self.device)
                for k, v in inputs.items()
            }

            with self.torch.no_grad():

                text_features = (
                    self.model.get_text_features(
                        **inputs
                    )
                )

                text_features = (
                    self._normalize_embedding(
                        text_features
                    )
                )

            avg_embedding = text_features.mean(
                dim=0
            )

            avg_embedding = avg_embedding / (
                avg_embedding.norm() + 1e-8
            )

            all_embeddings.append(
                avg_embedding.cpu().numpy()
            )

        return np.array(
            all_embeddings,
            dtype=np.float32
        )
   
    # =====================================================
    # NORMALIZE EMBEDDINGS
    # =====================================================

    def _normalize_embedding(self, embedding):

        import torch

        # Handle transformers output objects

        if hasattr(embedding, "pooler_output"):
            embedding = embedding.pooler_output

        elif hasattr(embedding, "last_hidden_state"):
            embedding = embedding.last_hidden_state.mean(dim=1)

        # Normalize tensor

        embedding = embedding / (
            torch.norm(
                embedding,
                dim=-1,
                keepdim=True
            ) + 1e-8
        )

        return embedding
    

    # =====================================================
    # ENCODE IMAGE
    # =====================================================

    def encode_image(self, image: Image.Image):

        image = image.convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
        }

        with self.torch.no_grad():

            image_features = (
                self.model.get_image_features(**inputs)
            )

            image_features = (
                self._normalize_embedding(
                    image_features
                )
            )

        image_features = (
            image_features
            .squeeze()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        image_features = image_features.reshape(-1)

        image_features = image_features / (
            np.linalg.norm(image_features) + 1e-8
        )

        return image_features

    # =====================================================
    # LOAD FAISS
    # =====================================================

    def _load_reference_index(self):

        import faiss

        if (
            not os.path.exists(CLIP_INDEX_PATH)
            or
            not os.path.exists(CLIP_METADATA_PATH)
        ):

            logger.warning(
                "Reference image index not found"
            )

            return

        self.ref_index = faiss.read_index(
            CLIP_INDEX_PATH
        )

        with open(
            CLIP_METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            self.ref_metadata = json.load(f)

        logger.info(
            f"Loaded reference index with "
            f"{self.ref_index.ntotal} images"
        )

    # =====================================================
    # IMPROVED CLASSIFICATION
    # =====================================================

    def zero_shot_classify(
        self,
        image: Image.Image,
        top_k=5
    ):

        image_emb = self.encode_image(image)

        # =====================================================
        # TEXT SIMILARITY
        # =====================================================

        text_similarities = (
            image_emb @ self.disease_text_embeddings.T
        )

        # =====================================================
        # IMAGE RETRIEVAL FROM FAISS
        # =====================================================

        faiss_scores = {}

        if self.ref_index is not None:

            D, I = self.ref_index.search(
                np.array([image_emb]).astype(np.float32),
                top_k
            )

            for score, idx in zip(D[0], I[0]):

                if idx >= len(self.ref_metadata):
                    continue

                metadata = self.ref_metadata[idx]

                disease = metadata.get(
                    "disease",
                    "Unknown"
                )

                if disease not in faiss_scores:
                    faiss_scores[disease] = []

                faiss_scores[disease].append(
                    float(score)
                )

        # =====================================================
        # COMBINE TEXT + IMAGE SCORES
        # =====================================================

        combined_results = []

        for idx, disease in enumerate(self.disease_names):

            text_score = float(
                text_similarities[idx]
            )

            image_score = 0.0

            if disease in faiss_scores:
                image_score = np.mean(
                    faiss_scores[disease]
                )

            # weighted fusion
            final_score = (
                0.35 * text_score
                +
                0.65 * image_score
            )

            combined_results.append({

                # Raw canonical key (e.g. "Potato___Late_blight") —
                # this is the SAME vocabulary PotatoCNNClassifier's
                # CLASS_NAMES uses, since both were built from the
                # same data/image_reference_index/{category} folders.
                # Keep this around so analyze_image() can compare
                # CNN vs. CLIP on matching raw keys instead of a
                # pretty display_name against a raw name.
                "disease": disease,

                "display_name": DISPLAY_NAMES.get(
                    disease,
                    disease
                ),

                "similarity": final_score,

                "text_score": round(
                    text_score,
                    4
                ),

                "image_score": round(
                    image_score,
                    4
                ),
            })

        combined_results = sorted(
            combined_results,
            key=lambda x: x["similarity"],
            reverse=True
        )

        return combined_results[:top_k]

    # =====================================================
    # MAIN ANALYSIS
    # =====================================================

    def analyze_image(self, image):

        # =====================================
        # CNN PREDICTION
        # =====================================

        cnn_result = self.cnn_classifier.predict(image)

        # Raw key, e.g. "Potato___Late_blight" — PotatoCNNClassifier's
        # CLASS_NAMES are the folder names, not prettified.
        cnn_prediction_raw = cnn_result["prediction"]

        cnn_confidence = cnn_result["confidence"]

        cnn_prediction_display = DISPLAY_NAMES.get(
            cnn_prediction_raw,
            cnn_prediction_raw
        )

        # =====================================
        # CLIP RETRIEVAL
        # =====================================

        clip_results = self.zero_shot_classify(
            image,
            top_k=5
        )

        top_clip = clip_results[0]

        # FIX: previously this compared clip_prediction (a pretty
        # "Late Blight" string) against cnn_prediction (a raw
        # "Potato___Late_blight" string) using substring matching.
        # "late blight" is never a substring of "potato___late_blight"
        # (underscore vs. space, plus the "Potato___" prefix), so the
        # agreement check almost never fired — even when CNN and CLIP
        # picked the exact same disease. That silently triggered the
        # "disagreement" confidence penalty on nearly every request.
        # Now compares the matching raw keys directly.
        clip_prediction_raw = top_clip["disease"]

        clip_prediction_display = top_clip["display_name"]

        clip_confidence = round(
            top_clip["similarity"] * 100,
            2
        )

        # =====================================
        # FINAL DECISION
        # =====================================

        # CNN is primary model

        final_prediction_raw = cnn_prediction_raw

        final_confidence = cnn_confidence

        agree = (clip_prediction_raw == cnn_prediction_raw)

        # Only boost if both agree strongly

        if agree and clip_confidence > 70:

            final_confidence = min(
                99,
                cnn_confidence + 5
            )

        # Penalize genuine disagreement

        elif not agree:

            final_confidence = max(
                35,
                cnn_confidence - 10
            )

        # =====================================
        # LOW CONFIDENCE HANDLING
        # =====================================

        if final_confidence < 45:

            final_prediction_display = "Uncertain"

        else:

            # FIX: previously returned the raw key
            # ("Potato___Late_blight") directly as both "prediction"
            # and "display_name" — this is what your logs showed
            # (prediction=Potato___Late_blight). Now mapped through
            # DISPLAY_NAMES like CLIP's own result already was.
            final_prediction_display = DISPLAY_NAMES.get(
                final_prediction_raw,
                final_prediction_raw
            )

        # =====================================
        # RAG QUERY
        # =====================================

        rag_query = (
            f"Potato plant appears affected by "
            f"{final_prediction_display}. "
            f"Provide symptoms, causes, and treatment."
        )

        return {

            "prediction": final_prediction_display,

            "display_name": final_prediction_display,

            "confidence": final_confidence,

            "cnn_prediction": cnn_prediction_display,

            "cnn_confidence": cnn_confidence,

            "clip_prediction": clip_prediction_display,

            "clip_confidence": clip_confidence,

            "top_candidates": clip_results,

            "rag_query": rag_query
        }