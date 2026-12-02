
"""
Farmer image storage service for the Potato Disease Diagnostic System.

Responsibilities:
1. Validate farmer-uploaded image files.
2. Store a safe copy of each image.
3. Record upload metadata in SQLite.
4. Associate the image with the final Dynamic CoT diagnosis.
5. Keep unclassified images in pending_review.

Important:
- This service does not run CNN inference.
- A CoT diagnosis is a provisional symptom-based label.
- Uploaded images are not automatically approved for model training.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import sqlite3
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image, UnidentifiedImageError


# ------------------------------------------------------------
# PATHS AND CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

UPLOAD_ROOT = PROJECT_ROOT / "data" / "farmer_uploads"

PENDING_DIR = UPLOAD_ROOT / "pending_review"

DIAGNOSIS_DIR = UPLOAD_ROOT / "by_cot_diagnosis"

METADATA_DIR = UPLOAD_ROOT / "metadata"

DATABASE_PATH = METADATA_DIR / "uploads.db"

MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB

ALLOWED_FORMATS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}


# ------------------------------------------------------------
# DIRECTORY INITIALIZATION
# ------------------------------------------------------------

def initialize_storage() -> None:
    """Create the required storage directories and database."""

    PENDING_DIR.mkdir(parents=True, exist_ok=True)
    DIAGNOSIS_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS farmer_uploads (
                upload_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                image_format TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                upload_time TEXT NOT NULL,
                consent_given INTEGER NOT NULL,
                cot_diagnosis TEXT,
                cot_status TEXT,
                storage_status TEXT NOT NULL,
                expert_verified INTEGER NOT NULL DEFAULT 0,
                training_eligible INTEGER NOT NULL DEFAULT 0,
                cnn_analysis_performed INTEGER NOT NULL DEFAULT 0
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_farmer_uploads_session
            ON farmer_uploads(session_id)
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_farmer_uploads_diagnosis
            ON farmer_uploads(cot_diagnosis)
            """
        )


# ------------------------------------------------------------
# DATABASE HELPERS
# ------------------------------------------------------------

def _connect() -> sqlite3.Connection:
    """Create a database connection with dictionary-like rows."""

    initialize_storage()

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def _get_upload(upload_id: str) -> Optional[Dict[str, Any]]:
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT *
            FROM farmer_uploads
            WHERE upload_id = ?
            """,
            (upload_id,),
        ).fetchone()

    return dict(row) if row else None


# ------------------------------------------------------------
# FILE VALIDATION
# ------------------------------------------------------------

def _validate_image(image_path: Path) -> tuple[str, str, int]:
    """Validate file existence, size and actual image format."""

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image file does not exist: {image_path}"
        )

    if not image_path.is_file():
        raise ValueError("The supplied image path is not a file.")

    file_size = image_path.stat().st_size

    if file_size <= 0:
        raise ValueError("The selected image file is empty.")

    if file_size > MAX_IMAGE_SIZE:
        raise ValueError(
            "Image size exceeds the 10 MB upload limit."
        )

    try:
        with Image.open(image_path) as image:
            image_format = image.format

            if image_format not in ALLOWED_FORMATS:
                raise ValueError(
                    "Unsupported image format. "
                    "Allowed formats: JPEG, PNG and WEBP."
                )

            image.verify()

    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "The selected file is not a valid image."
        ) from exc

    extension = ALLOWED_FORMATS[image_format]

    return image_format, extension, file_size


# ------------------------------------------------------------
# IMAGE HASH
# ------------------------------------------------------------

def _calculate_sha256(image_path: Path) -> str:
    """Calculate SHA256 for duplicate tracking and integrity checks."""

    digest = hashlib.sha256()

    with image_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


# ------------------------------------------------------------
# SAFE DIAGNOSIS FOLDER NAME
# ------------------------------------------------------------

def _safe_folder_name(diagnosis: str) -> str:
    """Convert a diagnosis into a safe folder name."""

    cleaned = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        diagnosis.strip(),
    ).strip("_")

    if not cleaned:
        return "Unspecified_Diagnosis"

    return cleaned[:80]


# ------------------------------------------------------------
# SAVE FARMER IMAGE
# ------------------------------------------------------------

def save_farmer_image(
    image_path: str | Path,
    session_id: str,
    consent_given: bool,
) -> Dict[str, Any]:
    """
    Save a validated image and register its metadata.

    The original source file is not modified.
    A separate copy is stored in pending_review.
    """

    if not consent_given:
        raise PermissionError(
            "Explicit consent is required before storing the image."
        )

    if not session_id or not str(session_id).strip():
        raise ValueError("A valid diagnostic session ID is required.")

    source_path = Path(image_path).expanduser().resolve()

    image_format, extension, file_size = _validate_image(
        source_path
    )

    upload_id = str(uuid.uuid4())

    stored_filename = f"{upload_id}{extension}"

    destination = PENDING_DIR / stored_filename

    sha256 = _calculate_sha256(source_path)

    upload_time = datetime.now(
        timezone.utc
    ).isoformat()

    initialize_storage()

    try:
        shutil.copy2(source_path, destination)

        with _connect() as connection:
            connection.execute(
                """
                INSERT INTO farmer_uploads (
                    upload_id,
                    session_id,
                    original_filename,
                    stored_filename,
                    storage_path,
                    image_format,
                    file_size_bytes,
                    sha256,
                    upload_time,
                    consent_given,
                    cot_diagnosis,
                    cot_status,
                    storage_status,
                    expert_verified,
                    training_eligible,
                    cnn_analysis_performed
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    upload_id,
                    str(session_id),
                    source_path.name,
                    stored_filename,
                    str(destination.relative_to(PROJECT_ROOT)),
                    image_format,
                    file_size,
                    sha256,
                    upload_time,
                    1,
                    None,
                    None,
                    "pending_review",
                    0,
                    0,
                    0,
                ),
            )

    except Exception:
        if destination.exists():
            destination.unlink()
        raise

    return {
        "upload_id": upload_id,
        "session_id": str(session_id),
        "original_filename": source_path.name,
        "stored_filename": stored_filename,
        "storage_path": str(
            destination.relative_to(PROJECT_ROOT)
        ),
        "image_format": image_format,
        "file_size_bytes": file_size,
        "upload_time": upload_time,
        "storage_status": "pending_review",
        "cnn_analysis_performed": False,
        "expert_verified": False,
        "training_eligible": False,
    }


# ------------------------------------------------------------
# ATTACH FINAL DYNAMIC COT DIAGNOSIS
# ------------------------------------------------------------

def attach_cot_diagnosis(
    upload_id: str,
    diagnosis: Optional[str],
    cot_status: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Associate the saved image with the final Dynamic CoT diagnosis.

    If a diagnosis exists, move the image into its diagnosis folder.
    If no diagnosis exists, leave it in pending_review.
    """

    if not upload_id:
        raise ValueError("Upload ID is required.")

    record = _get_upload(upload_id)

    if record is None:
        raise ValueError(
            f"No upload record found for upload ID: {upload_id}"
        )

    current_path = PROJECT_ROOT / record["storage_path"]

    if not current_path.exists():
        raise FileNotFoundError(
            f"Stored image could not be found: {current_path}"
        )

    diagnosis = (
        str(diagnosis).strip()
        if diagnosis is not None
        else ""
    )

    if not diagnosis:
        return {
            **record,
            "storage_status": "pending_review",
            "message": (
                "No final CoT diagnosis was available. "
                "Image remains in pending_review."
            ),
        }

    folder_name = _safe_folder_name(diagnosis)

    target_directory = DIAGNOSIS_DIR / folder_name

    target_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = target_directory / record["stored_filename"]

    if current_path.resolve() != destination.resolve():
        if destination.exists():
            raise FileExistsError(
                "The destination image already exists."
            )

        shutil.move(
            str(current_path),
            str(destination),
        )

    relative_path = str(
        destination.relative_to(PROJECT_ROOT)
    )

    with _connect() as connection:
        connection.execute(
            """
            UPDATE farmer_uploads
            SET
                storage_path = ?,
                cot_diagnosis = ?,
                cot_status = ?,
                storage_status = ?,
                expert_verified = 0,
                training_eligible = 0,
                cnn_analysis_performed = 0
            WHERE upload_id = ?
            """,
            (
                relative_path,
                diagnosis,
                cot_status,
                "organised_by_cot_diagnosis",
                upload_id,
            ),
        )

    updated_record = _get_upload(upload_id)

    return {
        **updated_record,
        "message": (
            "Image stored under the provisional Dynamic CoT "
            "diagnosis. Expert verification is still required."
        ),
    }


# ------------------------------------------------------------
# PUBLIC LOOKUP
# ------------------------------------------------------------

def get_upload_record(upload_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve an upload record using its upload ID."""

    return _get_upload(upload_id)


# ------------------------------------------------------------
# INITIALIZE WHEN MODULE IS IMPORTED
# ------------------------------------------------------------

initialize_storage()
