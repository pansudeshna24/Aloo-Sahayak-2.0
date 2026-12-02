"""
=========================================================
Aloo Sahayak 2.0
Formatting Utilities
=========================================================

Pure formatting helpers shared across frontend pages and
components.

This module contains no Streamlit or session-state logic.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from datetime import date, datetime
from typing import Any


# ==========================================================
# Text Formatting
# ==========================================================

def format_label(value: str) -> str:
    """Convert a key such as crop_age into Crop Age."""

    return str(value).replace("_", " ").replace("-", " ").strip().title()


def truncate_text(
    text: str,
    max_length: int = 100,
    suffix: str = "...",
) -> str:
    """Shorten text without exceeding the requested length."""

    text = str(text).strip()

    if max_length <= 0:
        return ""

    if len(text) <= max_length:
        return text

    available_length = max_length - len(suffix)

    if available_length <= 0:
        return suffix[:max_length]

    return f"{text[:available_length].rstrip()}{suffix}"


# ==========================================================
# Date and Time
# ==========================================================

def parse_datetime(value: Any) -> datetime | None:
    """Convert common date/time values into a datetime."""

    if isinstance(value, datetime):
        return value

    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())

    if not isinstance(value, str) or not value.strip():
        return None

    clean_value = value.strip().replace("Z", "+00:00")

    try:
        return datetime.fromisoformat(clean_value)
    except ValueError:
        pass

    supported_formats = (
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    )

    for date_format in supported_formats:
        try:
            return datetime.strptime(clean_value, date_format)
        except ValueError:
            continue

    return None


def format_date(
    value: Any,
    output_format: str = "%d %b %Y",
) -> str:
    """Format a date value for display."""

    parsed_value = parse_datetime(value)

    if parsed_value is None:
        return str(value) if value not in (None, "") else "Not available"

    return parsed_value.strftime(output_format)


def format_datetime(
    value: Any,
    output_format: str = "%d %b %Y, %I:%M %p",
) -> str:
    """Format a date and time value for display."""

    parsed_value = parse_datetime(value)

    if parsed_value is None:
        return str(value) if value not in (None, "") else "Not available"

    return parsed_value.strftime(output_format)


# ==========================================================
# Confidence
# ==========================================================

def normalize_percentage(value: Any) -> float | None:
    """Normalize a decimal or percentage into 0–100."""

    if value is None:
        return None

    try:
        percentage = float(value)
    except (TypeError, ValueError):
        return None

    if percentage <= 1:
        percentage *= 100

    return max(0.0, min(percentage, 100.0))


def format_percentage(
    value: Any,
    decimal_places: int = 1,
) -> str:
    """Format a decimal or percentage value."""

    percentage = normalize_percentage(value)

    if percentage is None:
        return "Not available"

    return f"{percentage:.{max(0, decimal_places)}f}%"


# ==========================================================
# File Size
# ==========================================================

def format_file_size(size_bytes: Any) -> str:
    """Convert a byte count into a readable file size."""

    try:
        size = max(0.0, float(size_bytes))
    except (TypeError, ValueError):
        return "Unknown size"

    units = ("bytes", "KB", "MB", "GB", "TB")

    for unit in units:
        if size < 1024 or unit == units[-1]:
            if unit == "bytes":
                return f"{size:.0f} {unit}"

            return f"{size:.2f} {unit}"

        size /= 1024

    return "Unknown size"


# ==========================================================
# Phone Number
# ==========================================================

def format_phone_number(phone: str) -> str:
    """Format a 10-digit Indian phone number for display."""

    digits = "".join(
        character
        for character in str(phone)
        if character.isdigit()
    )

    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]

    if len(digits) == 10:
        return f"+91 {digits[:5]} {digits[5:]}"

    return str(phone).strip()


# ==========================================================
# Generic Values
# ==========================================================

def format_value(value: Any) -> str:
    """Convert a general value into readable display text."""

    if value is None or value == "":
        return "Not available"

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(item) for item in value) or "None"

    if isinstance(value, dict):
        return ", ".join(
            f"{format_label(key)}: {format_value(item)}"
            for key, item in value.items()
        )

    return str(value)