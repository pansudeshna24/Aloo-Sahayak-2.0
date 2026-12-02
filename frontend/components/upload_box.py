"""
=========================================================
Aloo Sahayak 2.0
Image Upload Component
=========================================================

Reusable image uploader for Search and Diagnostic modes.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from pathlib import Path

import streamlit as st

from utils.constants import (
    ALLOWED_IMAGE_TYPES,
    MAX_IMAGE_SIZE_BYTES,
    MAX_IMAGE_SIZE_MB,
)
from utils.helpers import notify
from utils.session import get_uploaded_image, set_uploaded_image


# ==========================================================
# Image Validation
# ==========================================================

def _get_extension(uploaded_file) -> str:
    """Return the uploaded file extension."""

    filename = getattr(uploaded_file, "name", "")
    return Path(filename).suffix.lower().lstrip(".")


def _validate_image(uploaded_file) -> str | None:
    """Validate an uploaded image and return an error message."""

    if uploaded_file is None:
        return None

    extension = _get_extension(uploaded_file)

    if extension and extension not in ALLOWED_IMAGE_TYPES:
        allowed = ", ".join(
            file_type.upper()
            for file_type in ALLOWED_IMAGE_TYPES
        )

        return f"Unsupported image format. Please upload: {allowed}."

    file_size = getattr(uploaded_file, "size", 0)

    if file_size > MAX_IMAGE_SIZE_BYTES:
        return (
            f"The selected image exceeds the "
            f"{MAX_IMAGE_SIZE_MB} MB size limit."
        )

    mime_type = getattr(uploaded_file, "type", "")

    if mime_type and not mime_type.startswith("image/"):
        return "The selected file is not a valid image."

    return None


# ==========================================================
# Upload Input
# ==========================================================

def _render_file_uploader(key: str):
    """Render the device file uploader."""

    return st.file_uploader(
        "Choose a crop image",
        type=ALLOWED_IMAGE_TYPES,
        accept_multiple_files=False,
        key=f"{key}_file",
        help=(
            f"Supported formats: "
            f"{', '.join(ALLOWED_IMAGE_TYPES).upper()}. "
            f"Maximum size: {MAX_IMAGE_SIZE_MB} MB."
        ),
    )


# ==========================================================
# Camera Input
# ==========================================================

def _render_camera_input(key: str):
    """Render the camera capture input."""

    return st.camera_input(
        "Take a crop photo",
        key=f"{key}_camera",
        help="Keep the affected crop area clear and well lit.",
    )


# ==========================================================
# Upload Box
# ==========================================================

def render_upload_box(
    key: str = "crop_image",
    allow_camera: bool = True,
):
    """
    Render an image upload area.

    Returns the valid uploaded image or None. The selected
    image is also stored through the session manager.
    """

    with st.container(border=True):
        st.markdown("### 📷 Upload Crop Image")

        st.write(
            "Upload a clear image of the affected potato leaf, "
            "stem, plant, or tuber."
        )

        if allow_camera:
            source = st.radio(
                "Image source",
                options=("Upload Image", "Use Camera"),
                horizontal=True,
                key=f"{key}_source",
                label_visibility="collapsed",
            )

            if source == "Use Camera":
                uploaded_image = _render_camera_input(key)
            else:
                uploaded_image = _render_file_uploader(key)
        else:
            uploaded_image = _render_file_uploader(key)

        st.caption(
            "For better results, use good lighting and keep the "
            "affected area in focus."
        )

    if uploaded_image is None:
        return get_uploaded_image()

    validation_error = _validate_image(uploaded_image)

    if validation_error:
        set_uploaded_image(None)
        notify(validation_error, "error")
        return None

    set_uploaded_image(uploaded_image)

    file_size = getattr(uploaded_image, "size", 0)

    if file_size:
        size_mb = file_size / (1024 * 1024)
        notify(
            f"Image selected successfully ({size_mb:.2f} MB).",
            "success",
        )
    else:
        notify("Image selected successfully.", "success")

    return uploaded_image