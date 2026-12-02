"""
=========================================================
Aloo Sahayak 2.0
Authentication Routes
=========================================================

Handles signup, email verification, password login,
login MFA verification, token refresh, logout,
forgot/reset password, and OTP resend.
=========================================================
"""

import logging
import re
from datetime import datetime, timedelta

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
)
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.auth.jwt_handler import (
    create_access_token,
    create_refresh_token,
    verify_token,
)
from backend.auth.otp_service import (
    send_otp,
    verify_otp,
)
from backend.auth.password_hash import (
    hash_password,
    verify_password,
)
from backend.database.db import get_db
from backend.database.models import User
from backend.services.user_service import (
    increment_failed_attempts,
    is_account_locked,
    reset_failed_attempts,
)
from backend.utils.security import (
    sanitize_input,
    validate_password,
)


router = APIRouter()

logger = logging.getLogger("aloo_sahayak.auth")


# ==========================================================
# Temporary Verification State
# ==========================================================

pending_signup_users = {}
pending_login_users = {}
pending_password_resets = {}

# Purpose tags used inside pending_password_resets entries
RESET_STATE_OTP_PENDING = "otp_pending"
RESET_STATE_OTP_VERIFIED = "otp_verified"


# ==========================================================
# Constants
# ==========================================================

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

RESET_OTP_TTL_MINUTES = 10
RESET_TOKEN_TTL_MINUTES = 15
SIGNUP_OTP_TTL_MINUTES = 10
LOGIN_OTP_TTL_MINUTES = 5

# Minimum time between resend requests, per email/purpose
RESEND_COOLDOWN_SECONDS = 30


# ==========================================================
# Request Models
# ==========================================================

class SignupRequest(BaseModel):
    username: str
    email: str
    password: str


class VerifySignupOtpRequest(BaseModel):
    email: str
    otp: str


class LoginRequest(BaseModel):
    email: str
    password: str


class VerifyLoginOtpRequest(BaseModel):
    email: str
    otp: str


class RefreshTokenRequest(BaseModel):
    refresh_token: str


class ForgotPasswordRequest(BaseModel):
    email: str


class VerifyResetOtpRequest(BaseModel):
    email: str
    otp: str


class ResetPasswordRequest(BaseModel):
    email: str
    reset_token: str
    new_password: str


class ResendOtpRequest(BaseModel):
    email: str
    purpose: str  # "signup" | "login" | "reset"


# ==========================================================
# Helpers
# ==========================================================

def _normalize_email(email: str) -> str:
    """Sanitize and normalize an email address."""

    return sanitize_input(email).strip().lower()


def _is_valid_email(email: str) -> bool:
    """Basic structural validation for an email address."""

    return bool(email) and bool(EMAIL_REGEX.match(email))


def _require_valid_email(email: str) -> None:
    """Raise a 400 if the email fails basic format validation."""

    if not email:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email is required.",
        )

    if not _is_valid_email(email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Enter a valid email address.",
        )


def _safe_hash_password(password: str) -> str:
    """Hash a password, converting unexpected failures into a 500."""

    try:
        return hash_password(password)
    except Exception:
        logger.exception("Password hashing failed.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not process password. Please try again.",
        )


def _safe_verify_password(
    plain_password: str,
    hashed_password: str,
) -> bool:
    """Verify a password, treating unexpected failures as a mismatch."""

    try:
        return verify_password(plain_password, hashed_password)
    except Exception:
        logger.exception("Password verification failed.")
        return False


def _cleanup_expired_pending_users() -> None:
    """Remove expired entries from the signup pending-state dict."""

    now = datetime.utcnow()
    expired = [
        email
        for email, data in pending_signup_users.items()
        if now > data["expires"]
    ]

    for email in expired:
        del pending_signup_users[email]

    if expired:
        logger.info(
            "Cleaned up %d expired pending signup(s).",
            len(expired),
        )


def _cleanup_expired_pending_logins() -> None:
    """Remove expired entries from the login pending-state dict."""

    now = datetime.utcnow()
    expired = [
        email
        for email, data in pending_login_users.items()
        if now > data["expires"]
    ]

    for email in expired:
        del pending_login_users[email]

    if expired:
        logger.info(
            "Cleaned up %d expired pending login(s).",
            len(expired),
        )


def _cleanup_expired_password_resets() -> None:
    """Remove expired entries from the password-reset pending-state dict."""

    now = datetime.utcnow()
    expired = [
        email
        for email, data in pending_password_resets.items()
        if now > data["expires"]
    ]

    for email in expired:
        del pending_password_resets[email]

    if expired:
        logger.info(
            "Cleaned up %d expired pending password reset(s).",
            len(expired),
        )


def _cleanup_all_pending_state() -> None:
    """Run all pending-state cleanup helpers."""

    _cleanup_expired_pending_users()
    _cleanup_expired_pending_logins()
    _cleanup_expired_password_resets()


def _issue_tokens(
    user: User,
    db: Session,
) -> dict:
    """Create and persist authentication tokens."""

    token_data = {
        "sub": user.email,
        "user_id": user.id,
    }

    access_token = create_access_token(token_data)
    refresh_token = create_refresh_token(token_data)

    user.refresh_token = refresh_token

    db.commit()
    db.refresh(user)

    logger.info("Issued tokens for user_id=%s.", user.id)

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "username": user.username,
            "email": user.email,
        },
    }


# ==========================================================
# Signup
# ==========================================================

@router.post("/signup")
async def signup(
    request: SignupRequest,
    db: Session = Depends(get_db),
):
    """Validate signup details and send an email OTP."""

    _cleanup_all_pending_state()

    username = sanitize_input(
        request.username
    ).strip()

    email = _normalize_email(request.email)
    password = request.password

    if not username:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username is required.",
        )

    _require_valid_email(email)

    existing_email = db.query(User).filter(
        User.email == email
    ).first()

    if existing_email:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already exists.",
        )

    existing_username = db.query(User).filter(
        User.username == username
    ).first()

    if existing_username:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already exists.",
        )

    is_valid, message = validate_password(password)

    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=message,
        )

    pending_signup_users[email] = {
        "username": username,
        "email": email,
        "hashed_password": _safe_hash_password(password),
        "expires": (
            datetime.utcnow()
            + timedelta(minutes=SIGNUP_OTP_TTL_MINUTES)
        ),
        "last_sent": datetime.utcnow(),
    }

    await send_otp(email)

    logger.info("Signup OTP sent to %s.", email)

    return {
        "message": (
            "OTP sent to email. "
            "Verify OTP to complete signup."
        ),
        "email": email,
        "otp_required": True,
    }


# ==========================================================
# Verify Signup OTP
# ==========================================================

@router.post("/verify-signup-otp")
def verify_signup_otp(
    request: VerifySignupOtpRequest,
    db: Session = Depends(get_db),
):
    """Verify signup OTP and create the user account."""

    _cleanup_all_pending_state()

    email = _normalize_email(request.email)
    pending_user = pending_signup_users.get(email)

    if not pending_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Signup request not found. "
                "Please sign up again."
            ),
        )

    if datetime.utcnow() > pending_user["expires"]:
        del pending_signup_users[email]

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Signup request expired. Please sign up again.",
        )

    is_verified, message = verify_otp(
        email,
        request.otp,
    )

    if not is_verified:
        logger.warning("Failed signup OTP attempt for %s.", email)

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=message,
        )

    existing_user = db.query(User).filter(
        User.email == email
    ).first()

    if existing_user:
        del pending_signup_users[email]

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already exists.",
        )

    new_user = User(
        username=pending_user["username"],
        email=pending_user["email"],
        hashed_password=pending_user["hashed_password"],
        email_verified=True,
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    del pending_signup_users[email]

    logger.info("User created: user_id=%s email=%s.", new_user.id, email)

    return {
        "message": "User created successfully.",
        "user": {
            "id": new_user.id,
            "username": new_user.username,
            "email": new_user.email,
        },
    }


# ==========================================================
# Password Login
# ==========================================================

@router.post("/login")
async def login(
    request: LoginRequest,
    db: Session = Depends(get_db),
):
    """
    Validate the password and send a second-factor OTP.

    JWT tokens are issued only after OTP verification.
    """

    _cleanup_all_pending_state()

    email = _normalize_email(request.email)
    _require_valid_email(email)

    user = db.query(User).filter(
        User.email == email
    ).first()

    if not user:
        logger.warning("Login attempt for unknown email %s.", email)

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    if is_account_locked(user):
        logger.warning("Login attempt on locked account user_id=%s.", user.id)

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Account locked. "
                "Try again after 15 minutes."
            ),
        )

    if not _safe_verify_password(
        request.password,
        user.hashed_password,
    ):
        increment_failed_attempts(user, db)

        logger.warning("Failed login attempt for user_id=%s.", user.id)

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    reset_failed_attempts(user, db)

    pending_login_users[email] = {
        "user_id": user.id,
        "expires": (
            datetime.utcnow()
            + timedelta(minutes=LOGIN_OTP_TTL_MINUTES)
        ),
        "last_sent": datetime.utcnow(),
    }

    await send_otp(email)

    logger.info("Login OTP sent to %s.", email)

    return {
        "mfa_required": True,
        "email": email,
        "message": "Login OTP sent to your email.",
    }


# ==========================================================
# Verify Login OTP
# ==========================================================

@router.post("/verify-login-otp")
def verify_login_otp_route(
    request: VerifyLoginOtpRequest,
    db: Session = Depends(get_db),
):
    """Verify login OTP and issue JWT tokens."""

    _cleanup_all_pending_state()

    email = _normalize_email(request.email)
    pending_login = pending_login_users.get(email)

    if not pending_login:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Login verification request not found. "
                "Please enter your password again."
            ),
        )

    if datetime.utcnow() > pending_login["expires"]:
        del pending_login_users[email]

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Login OTP expired. "
                "Please enter your password again."
            ),
        )

    is_verified, message = verify_otp(
        email,
        request.otp,
    )

    if not is_verified:
        logger.warning("Failed login OTP attempt for %s.", email)

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=message,
        )

    user = db.query(User).filter(
        User.id == pending_login["user_id"]
    ).first()

    if not user:
        del pending_login_users[email]

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User account not found.",
        )

    del pending_login_users[email]

    return _issue_tokens(user, db)


# ==========================================================
# Refresh Access Token
# ==========================================================

@router.post("/refresh-token")
def refresh_access_token(
    request: RefreshTokenRequest,
    db: Session = Depends(get_db),
):
    """Create a new access token from a refresh token."""

    payload = verify_token(request.refresh_token)

    if not payload or payload.get("type") != "refresh":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token.",
        )

    email = payload.get("sub")

    if not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token.",
        )

    user = db.query(User).filter(
        User.email == email
    ).first()

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    if user.refresh_token != request.refresh_token:
        logger.warning(
            "Refresh token mismatch/reuse for user_id=%s.", user.id
        )

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token expired or revoked.",
        )

    new_access_token = create_access_token(
        {
            "sub": user.email,
            "user_id": user.id,
        }
    )

    logger.info("Access token refreshed for user_id=%s.", user.id)

    return {
        "access_token": new_access_token,
        "token_type": "bearer",
    }


# ==========================================================
# Logout
# ==========================================================

@router.post("/logout")
async def logout():
    """Acknowledge logout."""

    return {
        "message": "Logout successful.",
    }


# ==========================================================
# Forgot Password
# ==========================================================

@router.post("/forgot-password")
async def forgot_password(
    request: ForgotPasswordRequest,
    db: Session = Depends(get_db),
):
    """
    Start the password reset flow by sending an OTP.

    Always returns a generic success message, whether or not
    the email exists, to avoid leaking account existence.
    """

    _cleanup_all_pending_state()

    email = _normalize_email(request.email)
    _require_valid_email(email)

    generic_response = {
        "message": (
            "If an account exists for this email, "
            "a password reset OTP has been sent."
        ),
        "email": email,
    }

    user = db.query(User).filter(
        User.email == email
    ).first()

    if not user:
        logger.info(
            "Forgot-password request for non-existent email %s.", email
        )
        return generic_response

    pending_password_resets[email] = {
        "user_id": user.id,
        "state": RESET_STATE_OTP_PENDING,
        "reset_token": None,
        "expires": (
            datetime.utcnow()
            + timedelta(minutes=RESET_OTP_TTL_MINUTES)
        ),
        "last_sent": datetime.utcnow(),
    }

    await send_otp(email)

    logger.info("Password reset OTP sent to %s.", email)

    return generic_response


# ==========================================================
# Verify Reset OTP
# ==========================================================

@router.post("/verify-reset-otp")
def verify_reset_otp(
    request: VerifyResetOtpRequest,
    db: Session = Depends(get_db),
):
    """Verify the password-reset OTP and issue a short-lived reset token."""

    _cleanup_all_pending_state()

    email = _normalize_email(request.email)
    pending_reset = pending_password_resets.get(email)

    if not pending_reset:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Password reset request not found. "
                "Please start again."
            ),
        )

    if datetime.utcnow() > pending_reset["expires"]:
        del pending_password_resets[email]

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password reset request expired. Please start again.",
        )

    is_verified, message = verify_otp(
        email,
        request.otp,
    )

    if not is_verified:
        logger.warning("Failed password reset OTP attempt for %s.", email)

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=message,
        )

    reset_token = create_access_token(
        {
            "sub": email,
            "user_id": pending_reset["user_id"],
            "purpose": "password_reset",
        },
        expires_delta=timedelta(minutes=RESET_TOKEN_TTL_MINUTES),
    )

    pending_reset["state"] = RESET_STATE_OTP_VERIFIED
    pending_reset["reset_token"] = reset_token
    pending_reset["expires"] = (
        datetime.utcnow()
        + timedelta(minutes=RESET_TOKEN_TTL_MINUTES)
    )

    logger.info("Password reset OTP verified for %s.", email)

    return {
        "message": "OTP verified. You may now reset your password.",
        "reset_token": reset_token,
        "expires_in_minutes": RESET_TOKEN_TTL_MINUTES,
    }


# ==========================================================
# Reset Password
# ==========================================================

@router.post("/reset-password")
def reset_password(
    request: ResetPasswordRequest,
    db: Session = Depends(get_db),
):
    """Reset a user's password using a verified reset token."""

    _cleanup_all_pending_state()

    email = _normalize_email(request.email)
    pending_reset = pending_password_resets.get(email)

    if not pending_reset or pending_reset["state"] != RESET_STATE_OTP_VERIFIED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "No verified password reset request found. "
                "Please verify OTP first."
            ),
        )

    if datetime.utcnow() > pending_reset["expires"]:
        del pending_password_resets[email]

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Reset token expired. Please start again.",
        )

    if request.reset_token != pending_reset["reset_token"]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid reset token.",
        )

    payload = verify_token(request.reset_token)

    if (
        not payload
        or payload.get("purpose") != "password_reset"
        or payload.get("sub") != email
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired reset token.",
        )

    is_valid, message = validate_password(request.new_password)

    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=message,
        )

    user = db.query(User).filter(
        User.id == pending_reset["user_id"]
    ).first()

    if not user:
        del pending_password_resets[email]

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User account not found.",
        )

    user.hashed_password = _safe_hash_password(request.new_password)

    # Invalidate any existing refresh token so old sessions are
    # forced to log in again with the new password.
    user.refresh_token = None

    reset_failed_attempts(user, db)

    db.commit()
    db.refresh(user)

    del pending_password_resets[email]

    logger.info("Password reset completed for user_id=%s.", user.id)

    return {
        "message": (
            "Password reset successful. "
            "Please log in with your new password."
        ),
    }


# ==========================================================
# Resend OTP
# ==========================================================

@router.post("/resend-otp")
async def resend_otp(
    request: ResendOtpRequest,
    db: Session = Depends(get_db),
):
    """Resend an OTP for signup, login, or password reset flows."""

    _cleanup_all_pending_state()

    email = _normalize_email(request.email)
    purpose = sanitize_input(request.purpose).strip().lower()

    _require_valid_email(email)

    if purpose not in ("signup", "login", "reset"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Purpose must be one of: signup, login, reset.",
        )

    state_map = {
        "signup": pending_signup_users,
        "login": pending_login_users,
        "reset": pending_password_resets,
    }
    ttl_map = {
        "signup": SIGNUP_OTP_TTL_MINUTES,
        "login": LOGIN_OTP_TTL_MINUTES,
        "reset": RESET_OTP_TTL_MINUTES,
    }

    store = state_map[purpose]
    pending_entry = store.get(email)

    if not pending_entry:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "No pending request found for this email. "
                "Please start the process again."
            ),
        )

    # For the reset flow, only allow resend while still awaiting the
    # initial OTP, not after a reset token has already been issued.
    if purpose == "reset" and pending_entry.get("state") == RESET_STATE_OTP_VERIFIED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="OTP already verified. Proceed to reset your password.",
        )

    last_sent = pending_entry.get("last_sent")

    if last_sent:
        seconds_since_last = (
            datetime.utcnow() - last_sent
        ).total_seconds()

        if seconds_since_last < RESEND_COOLDOWN_SECONDS:
            wait_seconds = int(
                RESEND_COOLDOWN_SECONDS - seconds_since_last
            )

            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    f"Please wait {wait_seconds} seconds "
                    "before requesting another OTP."
                ),
            )

    pending_entry["expires"] = (
        datetime.utcnow()
        + timedelta(minutes=ttl_map[purpose])
    )
    pending_entry["last_sent"] = datetime.utcnow()

    await send_otp(email)

    logger.info("Resent %s OTP to %s.", purpose, email)

    return {
        "message": "OTP resent successfully.",
        "email": email,
        "purpose": purpose,
    }