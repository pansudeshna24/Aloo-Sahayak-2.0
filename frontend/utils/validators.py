"""
=========================================================
Aloo Sahayak 2.0
Validation Utilities
=========================================================

Reusable input-validation helpers.

This module contains no Streamlit or session-state logic.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import re
from pathlib import Path
from typing import Any

from utils.constants import (
    ALLOWED_IMAGE_TYPES,
    MAX_IMAGE_SIZE_BYTES,
)


# ==========================================================
# General Validation
# ==========================================================

def is_empty(value: Any) -> bool:
    """Return whether a value should be treated as empty."""

    if value is None:
        return True

    if isinstance(value, str):
        return not value.strip()

    if isinstance(value, (list, tuple, set, dict)):
        return len(value) == 0

    return False


def validate_required_fields(
    data: dict[str, Any],
    required_fields: list[str],
) -> dict[str, str]:
    """Return validation errors for missing required fields."""

    errors = {}

    for field in required_fields:
        if is_empty(data.get(field)):
            label = field.replace("_", " ").title()
            errors[field] = f"{label} is required."

    return errors


# ==========================================================
# Name Validation
# ==========================================================

def is_valid_name(
    name: str,
    min_length: int = 2,
    max_length: int = 100,
) -> bool:
    """Return whether a person's name is valid."""

    clean_name = str(name).strip()

    if not min_length <= len(clean_name) <= max_length:
        return False

    return bool(
        re.fullmatch(
            r"[A-Za-zÀ-ÖØ-öø-ÿ\u0900-\u097F"
            r"\u0980-\u09FF\u0A80-\u0AFF"
            r"\u0B80-\u0BFF\u0C00-\u0CFF"
            r"\u0C80-\u0CFF\u0D00-\u0D7F"
            r" .'’-]+",
            clean_name,
        )
    )


# ==========================================================
# Email Validation
# ==========================================================

def is_valid_email(email: str) -> bool:
    """Return whether an email address has a valid format."""

    clean_email = str(email).strip()

    if len(clean_email) > 254:
        return False

    pattern = (
        r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+"
        r"@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}"
        r"[A-Za-z0-9])?"
        r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}"
        r"[A-Za-z0-9])?)+$"
    )

    return bool(re.fullmatch(pattern, clean_email))


# ==========================================================
# Phone Validation
# ==========================================================

def normalize_phone(phone: str) -> str:
    """Remove common formatting characters from a phone."""

    clean_phone = re.sub(
        r"[\s()+.-]",
        "",
        str(phone),
    )

    if clean_phone.startswith("91") and len(clean_phone) == 12:
        clean_phone = clean_phone[2:]

    return clean_phone


def is_valid_phone(
    phone: str,
    min_digits: int = 10,
    max_digits: int = 15,
) -> bool:
    """Return whether a phone number has a valid length."""

    normalized_phone = normalize_phone(phone)

    return (
        normalized_phone.isdigit()
        and min_digits <= len(normalized_phone) <= max_digits
    )


# ==========================================================
# Password Validation
# ==========================================================

def get_password_errors(
    password: str,
    min_length: int = 8,
) -> list[str]:
    """Return all password validation errors."""

    errors = []

    if len(password) < min_length:
        errors.append(
            f"Password must contain at least {min_length} characters."
        )

    if not re.search(r"[A-Z]", password):
        errors.append(
            "Password must contain at least one uppercase letter."
        )

    if not re.search(r"[a-z]", password):
        errors.append(
            "Password must contain at least one lowercase letter."
        )

    if not re.search(r"\d", password):
        errors.append(
            "Password must contain at least one number."
        )

    if not re.search(r"[^A-Za-z0-9]", password):
        errors.append(
            "Password must contain at least one special character."
        )

    if re.search(r"\s", password):
        errors.append("Password must not contain spaces.")

    return errors


def is_valid_password(
    password: str,
    min_length: int = 8,
) -> bool:
    """Return whether a password meets all requirements."""

    return not get_password_errors(
        password,
        min_length=min_length,
    )


def passwords_match(
    password: str,
    confirm_password: str,
) -> bool:
    """Return whether password confirmation matches."""

    return bool(password) and password == confirm_password


# ==========================================================
# OTP Validation
# ==========================================================

def is_valid_otp(
    otp: str,
    length: int = 6,
) -> bool:
    """Return whether an OTP contains the expected digits."""

    clean_otp = str(otp).strip()

    return clean_otp.isdigit() and len(clean_otp) == length


# ==========================================================
# Image Validation
# ==========================================================

def get_file_extension(filename: str) -> str:
    """Return a lowercase filename extension."""

    return Path(str(filename)).suffix.lower().lstrip(".")


def is_allowed_image_type(filename: str) -> bool:
    """Return whether an image extension is supported."""

    return get_file_extension(filename) in ALLOWED_IMAGE_TYPES


def is_valid_file_size(
    size_bytes: int,
    maximum_size: int = MAX_IMAGE_SIZE_BYTES,
) -> bool:
    """Return whether a file is within the size limit."""

    try:
        size = int(size_bytes)
    except (TypeError, ValueError):
        return False

    return 0 < size <= maximum_size


def validate_uploaded_image(uploaded_file) -> str | None:
    """Validate an uploaded image and return an error."""

    if uploaded_file is None:
        return "Please select an image."

    filename = getattr(uploaded_file, "name", "")
    file_size = getattr(uploaded_file, "size", 0)
    mime_type = getattr(uploaded_file, "type", "")

    if filename and not is_allowed_image_type(filename):
        allowed_types = ", ".join(
            file_type.upper()
            for file_type in ALLOWED_IMAGE_TYPES
        )

        return (
            f"Unsupported image format. "
            f"Please upload: {allowed_types}."
        )

    if not is_valid_file_size(file_size):
        maximum_mb = MAX_IMAGE_SIZE_BYTES / (1024 * 1024)

        return (
            f"Image must be larger than 0 bytes and no more "
            f"than {maximum_mb:.0f} MB."
        )

    if mime_type and not mime_type.startswith("image/"):
        return "The selected file is not a valid image."

    return None


# ==========================================================
# Signup Validation
# ==========================================================

def validate_signup_data(
    *,
    full_name: str,
    email: str,
    phone: str,
    password: str,
    confirm_password: str,
) -> dict[str, str]:
    """Validate signup data and return field errors."""

    errors = {}

    if not is_valid_name(full_name):
        errors["full_name"] = "Please enter a valid full name."

    if not is_valid_email(email):
        errors["email"] = "Please enter a valid email address."

    if not is_valid_phone(phone):
        errors["phone"] = "Please enter a valid phone number."

    password_errors = get_password_errors(password)

    if password_errors:
        errors["password"] = password_errors[0]

    if not passwords_match(password, confirm_password):
        errors["confirm_password"] = "Passwords do not match."

    return errors