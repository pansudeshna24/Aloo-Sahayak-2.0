"""
=========================================================
Aloo Sahayak 2.0
Profile Service
=========================================================

Handles authenticated user-profile communication with the
FastAPI backend.

This module contains no Streamlit UI or session-state logic.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from typing import Any

from services.api import (
    APIError,
    api_get,
    api_put,
    get_response_data,
)
from utils.constants import AUTH_ENDPOINTS


# ==========================================================
# Response Validation
# ==========================================================

def _parse_profile_response(response) -> dict[str, Any]:
    """Parse and validate a profile API response."""

    data = get_response_data(response)

    if not isinstance(data, dict):
        raise APIError(
            "The profile service returned an invalid response."
        )

    profile = data.get("user", data)

    if not isinstance(profile, dict):
        raise APIError(
            "The user profile has an invalid format."
        )

    return profile


# ==========================================================
# Fetch Profile
# ==========================================================

def get_profile() -> dict[str, Any]:
    """Fetch the authenticated user's profile."""

    response = api_get(
        AUTH_ENDPOINTS["profile"],
        authenticated=True,
    )

    return _parse_profile_response(response)


# ==========================================================
# Update Profile
# ==========================================================

def update_profile(
    *,
    full_name: str,
    email: str,
    phone: str | None = None,
    location: str | None = None,
    organization: str | None = None,
) -> dict[str, Any]:
    """Update editable user-profile information."""

    clean_name = full_name.strip()
    clean_email = email.strip().lower()

    if len(clean_name) < 2:
        raise ValueError(
            "Full name must contain at least 2 characters."
        )

    if not clean_email:
        raise ValueError("Email address is required.")

    payload: dict[str, Any] = {
        "full_name": clean_name,
        "email": clean_email,
    }

    if phone is not None:
        payload["phone"] = phone.strip()

    if location is not None:
        payload["location"] = location.strip()

    if organization is not None:
        payload["organization"] = organization.strip()

    response = api_put(
        AUTH_ENDPOINTS["profile"],
        json_data=payload,
        authenticated=True,
    )

    if response.status_code == 204 or not response.content:
        return payload

    return _parse_profile_response(response)