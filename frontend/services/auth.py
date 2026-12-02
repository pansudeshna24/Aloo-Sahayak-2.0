"""
=========================================================
Aloo Sahayak 2.0
Authentication Service
=========================================================

Handles authentication communication with FastAPI.
Contains no Streamlit UI or navigation logic.
=========================================================
"""

from typing import Any

from services.api import (
    APIError,
    api_get,
    api_post,
    get_response_data,
)
from utils.constants import AUTH_ENDPOINTS


def _get_dict_response(response) -> dict[str, Any]:
    """Parse an API response as a dictionary."""

    data = get_response_data(response)

    if not isinstance(data, dict):
        raise APIError(
            "The authentication server returned "
            "an invalid response."
        )

    return data


def register_user(
    full_name: str,
    email: str,
    phone: str,
    password: str,
) -> dict[str, Any]:
    """
    Start registration and send the backend signup OTP.

    Phone is retained in the frontend signature but is not
    sent because the current backend schema does not accept it.
    """

    username = full_name.strip()
    clean_email = email.strip().lower()

    if not username:
        raise ValueError("Full name is required.")

    if not clean_email:
        raise ValueError("Email address is required.")

    if not password:
        raise ValueError("Password is required.")

    response = api_post(
        AUTH_ENDPOINTS["register"],
        json_data={
            "username": username,
            "email": clean_email,
            "password": password,
        },
        authenticated=False,
    )

    return _get_dict_response(response)


def authenticate_user(
    email: str,
    password: str,
    remember_me: bool = False,
) -> dict[str, Any]:
    """
    Authenticate using email and password.

    remember_me remains available to the UI but is not sent
    because the current backend schema does not accept it.
    """

    clean_email = email.strip().lower()

    if not clean_email:
        raise ValueError("Email address is required.")

    if not password:
        raise ValueError("Password is required.")

    response = api_post(
        AUTH_ENDPOINTS["login"],
        json_data={
            "email": clean_email,
            "password": password,
        },
        authenticated=False,
    )

    return _get_dict_response(response)


def logout_user_from_server() -> None:
    """Notify the backend that the user is logging out."""

    api_post(
        AUTH_ENDPOINTS["logout"],
        authenticated=True,
    )


def fetch_current_profile() -> dict[str, Any]:
    """Fetch the authenticated user's profile."""

    response = api_get(
        AUTH_ENDPOINTS["profile"],
        authenticated=True,
    )

    return _get_dict_response(response)


def refresh_access_token(
    refresh_token: str,
) -> dict[str, Any]:
    """Request a new access token."""

    clean_token = refresh_token.strip()

    if not clean_token:
        raise ValueError("A refresh token is required.")

    response = api_post(
        AUTH_ENDPOINTS["refresh"],
        json_data={
            "refresh_token": clean_token,
        },
        authenticated=False,
    )

    return _get_dict_response(response)


def verify_otp(
    email: str,
    otp: str,
    purpose: str = "verification",
) -> dict[str, Any]:
    """Verify the OTP generated during signup."""

    clean_email = email.strip().lower()
    clean_otp = otp.strip()

    if not clean_email:
        raise ValueError("Email address is required.")

    if not clean_otp:
        raise ValueError("OTP is required.")

    response = api_post(
        AUTH_ENDPOINTS["verify_otp"],
        json_data={
            "email": clean_email,
            "otp": clean_otp,
        },
        authenticated=False,
    )

    return _get_dict_response(response)


def verify_login_otp(
    email: str,
    otp: str,
) -> dict[str, Any]:
    """Verify login OTP and return authentication tokens."""

    clean_email = email.strip().lower()
    clean_otp = otp.strip()

    if not clean_email:
        raise ValueError("Email address is required.")

    if not clean_otp:
        raise ValueError("OTP is required.")

    response = api_post(
        AUTH_ENDPOINTS["verify_login_otp"],
        json_data={
            "email": clean_email,
            "otp": clean_otp,
        },
        authenticated=False,
    )

    return _get_dict_response(response)


def request_password_reset(
    email: str,
) -> dict[str, Any]:
    """
    Start the forgot-password flow and send a reset OTP.

    The backend always returns a generic success message,
    regardless of whether the email exists, so the frontend
    should not use this response to infer account existence.
    """

    clean_email = email.strip().lower()

    if not clean_email:
        raise ValueError("Email address is required.")

    response = api_post(
        AUTH_ENDPOINTS["forgot_password"],
        json_data={
            "email": clean_email,
        },
        authenticated=False,
    )

    return _get_dict_response(response)


def verify_reset_otp(
    email: str,
    otp: str,
) -> dict[str, Any]:
    """
    Verify the password-reset OTP.

    Returns a dict containing a short-lived "reset_token" that
    must be passed to reset_password to complete the flow.
    """

    clean_email = email.strip().lower()
    clean_otp = otp.strip()

    if not clean_email:
        raise ValueError("Email address is required.")

    if not clean_otp:
        raise ValueError("OTP is required.")

    response = api_post(
        AUTH_ENDPOINTS["verify_reset_otp"],
        json_data={
            "email": clean_email,
            "otp": clean_otp,
        },
        authenticated=False,
    )

    return _get_dict_response(response)


def reset_password(
    email: str,
    reset_token: str,
    new_password: str,
) -> dict[str, Any]:
    """Reset the user's password using a verified reset token."""

    clean_email = email.strip().lower()
    clean_token = reset_token.strip()

    if not clean_email:
        raise ValueError("Email address is required.")

    if not clean_token:
        raise ValueError("A reset token is required.")

    if not new_password:
        raise ValueError("A new password is required.")

    response = api_post(
        AUTH_ENDPOINTS["reset_password"],
        json_data={
            "email": clean_email,
            "reset_token": clean_token,
            "new_password": new_password,
        },
        authenticated=False,
    )

    return _get_dict_response(response)


def resend_otp(
    email: str,
    purpose: str,
) -> dict[str, Any]:
    """
    Resend an OTP for a given flow.

    purpose must be one of: "signup", "login", "reset".
    """

    clean_email = email.strip().lower()
    clean_purpose = purpose.strip().lower()

    if not clean_email:
        raise ValueError("Email address is required.")

    if clean_purpose not in ("signup", "login", "reset"):
        raise ValueError(
            "Purpose must be one of: signup, login, reset."
        )

    response = api_post(
        AUTH_ENDPOINTS["resend_otp"],
        json_data={
            "email": clean_email,
            "purpose": clean_purpose,
        },
        authenticated=False,
    )

    return _get_dict_response(response)