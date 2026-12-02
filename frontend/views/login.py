"""
=========================================================
Aloo Sahayak 2.0
Login Page
=========================================================

Authenticates an existing user using password and email OTP.
Also handles the forgot-password / reset-password flow.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import re
from typing import Any

import streamlit as st

from components.navbar import render_logo
from components.theme_toggle import render_theme_toggle
from services.api import APIError
from services.auth import (
    authenticate_user,
    request_password_reset,
    resend_otp,
    reset_password,
    verify_login_otp,
    verify_reset_otp,
)
from utils.constants import (
    APP_NAME,
    APP_SUBTITLE,
    PAGES,
)
from utils.helpers import notify, render_html
from utils.session import (
    login_user,
    navigate,
)


# ==========================================================
# Login State
# ==========================================================

LOGIN_OTP_EMAIL_KEY = "login_otp_email"

# Forgot-password flow: "" | "email" | "otp" | "reset"
RESET_STAGE_KEY = "reset_password_stage"
RESET_EMAIL_KEY = "reset_password_email"
RESET_TOKEN_KEY = "reset_password_token"


# ==========================================================
# Validation
# ==========================================================

def _validate_email(email: str) -> bool:
    """Return whether an email has a valid format."""

    pattern = (
        r"^[A-Za-z0-9._%+-]+"
        r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
    )

    return bool(re.fullmatch(pattern, email.strip()))


def _validate_new_password(
    password: str,
    confirm_password: str,
) -> str | None:
    """Validate a new password entered during reset."""

    if len(password) < 8:
        return "Password must contain at least 8 characters."

    if not re.search(r"[A-Za-z]", password):
        return "Password must contain at least one letter."

    if not re.search(r"\d", password):
        return "Password must contain at least one number."

    if password != confirm_password:
        return "Passwords do not match."

    return None


def _reset_forgot_password_state() -> None:
    """Clear all forgot-password session state."""

    st.session_state[RESET_STAGE_KEY] = ""
    st.session_state[RESET_EMAIL_KEY] = ""
    st.session_state[RESET_TOKEN_KEY] = ""


# ==========================================================
# Authentication Response
# ==========================================================

def _build_session_data(
    response: dict[str, Any],
) -> dict[str, Any]:
    """Convert an authentication response into session data."""

    user = response.get("user", {})

    if not isinstance(user, dict):
        user = {}

    access_token = response.get("access_token", "")
    refresh_token = response.get("refresh_token", "")

    if not access_token:
        raise APIError(
            "Login succeeded, but the server did not "
            "return an access token."
        )

    return {
        "username": (
            user.get("username")
            or user.get("full_name")
            or response.get("username")
            or response.get("full_name")
            or ""
        ),
        "email": (
            user.get("email")
            or response.get("email")
            or ""
        ),
        "user_id": (
            user.get("user_id")
            or user.get("id")
            or response.get("user_id")
            or response.get("id")
        ),
        "access_token": access_token,
        "refresh_token": refresh_token,
    }


# ==========================================================
# Page Header
# ==========================================================

def _render_login_header() -> None:
    """Render the Login page logo and heading."""

    _, logo_column, _ = st.columns([1, 1, 1])

    with logo_column:
        render_logo(width=90)

    render_html(
        f"""
        <div style="text-align:center; margin-bottom:1.25rem;">
            <h1 style="margin-bottom:0.25rem;">
                {APP_NAME}
            </h1>

            <p style="margin:0; opacity:0.75;">
                {APP_SUBTITLE}
            </p>

            <h3
                style="
                    margin-top:1.25rem;
                    margin-bottom:0.25rem;
                "
            >
                Welcome Back
            </h3>

            <p style="margin:0; opacity:0.7;">
                Log in securely with your password and email OTP.
            </p>
        </div>
        """
    )


# ==========================================================
# Password Login
# ==========================================================

def _render_login_form() -> None:
    """Render password login or OTP verification."""

    pending_email = st.session_state.get(
        LOGIN_OTP_EMAIL_KEY,
        "",
    )

    if pending_email:
        _render_login_otp_form(pending_email)
        return

    with st.form(
        "login_form",
        clear_on_submit=False,
        border=True,
    ):
        email = st.text_input(
            "Email Address",
            placeholder="farmer@example.com",
        )

        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password",
        )

        remember_me = st.checkbox("Remember me")

        submitted = st.form_submit_button(
            "Continue Secure Login",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        return

    clean_email = email.strip().lower()

    if not clean_email:
        notify(
            "Please enter your email address.",
            "warning",
        )
        return

    if not password:
        notify(
            "Please enter your password.",
            "warning",
        )
        return

    try:
        with st.spinner("Checking your credentials..."):
            response = authenticate_user(
                email=clean_email,
                password=password,
                remember_me=remember_me,
            )

    except (APIError, ValueError) as error:
        notify(str(error), "error")
        return

    if not response.get("mfa_required"):
        notify(
            "The server did not request OTP verification.",
            "error",
        )
        return

    st.session_state[
        LOGIN_OTP_EMAIL_KEY
    ] = clean_email

    st.rerun()


# ==========================================================
# Login OTP Verification
# ==========================================================

def _render_login_otp_form(
    email: str,
) -> None:
    """Render and process second-factor login OTP."""

    st.success(
        f"A login OTP was sent to {email}."
    )

    st.info(
        "Enter the newest 6-digit OTP within 5 minutes."
    )

    with st.form(
        "login_otp_form",
        clear_on_submit=False,
        border=True,
    ):
        otp = st.text_input(
            "Login OTP",
            placeholder="Enter the 6-digit OTP",
            max_chars=6,
        )

        submitted = st.form_submit_button(
            "Verify OTP and Login",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        clean_otp = otp.strip()

        if not clean_otp.isdigit() or len(clean_otp) != 6:
            notify(
                "Please enter a valid 6-digit OTP.",
                "warning",
            )
            return

        try:
            with st.spinner("Verifying secure login..."):
                response = verify_login_otp(
                    email=email,
                    otp=clean_otp,
                )

                session_data = _build_session_data(
                    response
                )

        except (APIError, ValueError) as error:
            notify(str(error), "error")
            return

        st.session_state[
            LOGIN_OTP_EMAIL_KEY
        ] = ""

        login_user(session_data)
        navigate(PAGES["home"])
        st.rerun()

    action_column, cancel_column = st.columns(2)

    with action_column:
        if st.button(
            "Resend OTP",
            use_container_width=True,
            key="resend_login_otp",
        ):
            try:
                with st.spinner("Resending OTP..."):
                    resend_otp(
                        email=email,
                        purpose="login",
                    )

            except (APIError, ValueError) as error:
                notify(str(error), "error")
                return

            notify(
                "A new OTP has been sent to your email.",
                "success",
            )

    with cancel_column:
        if st.button(
            "Cancel and Enter Password Again",
            use_container_width=True,
            key="cancel_login_otp",
        ):
            st.session_state[
                LOGIN_OTP_EMAIL_KEY
            ] = ""

            st.rerun()


# ==========================================================
# Forgot Password — Step 1: Request OTP
# ==========================================================

def _render_forgot_password_email_form() -> None:
    """Render the form to request a password reset OTP."""

    st.info(
        "Enter the email address associated with your account. "
        "We'll send you a one-time code to reset your password."
    )

    with st.form(
        "forgot_password_email_form",
        clear_on_submit=False,
        border=True,
    ):
        email = st.text_input(
            "Email Address",
            placeholder="farmer@example.com",
        )

        submitted = st.form_submit_button(
            "Send Reset OTP",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        clean_email = email.strip().lower()

        if not _validate_email(clean_email):
            notify(
                "Please enter a valid email address.",
                "warning",
            )
            return

        try:
            with st.spinner("Sending reset OTP..."):
                request_password_reset(email=clean_email)

        except (APIError, ValueError) as error:
            notify(str(error), "error")
            return

        st.session_state[RESET_EMAIL_KEY] = clean_email
        st.session_state[RESET_STAGE_KEY] = "otp"
        st.rerun()

    if st.button(
        "Back to Login",
        use_container_width=True,
        key="forgot_password_back_to_login",
    ):
        _reset_forgot_password_state()
        st.rerun()


# ==========================================================
# Forgot Password — Step 2: Verify OTP
# ==========================================================

def _render_forgot_password_otp_form(
    email: str,
) -> None:
    """Render and process the password reset OTP."""

    st.success(f"A password reset OTP was sent to {email}.")

    st.info(
        "Enter the newest 6-digit OTP within 10 minutes."
    )

    with st.form(
        "forgot_password_otp_form",
        clear_on_submit=False,
        border=True,
    ):
        otp = st.text_input(
            "Reset OTP",
            placeholder="Enter the 6-digit OTP",
            max_chars=6,
        )

        submitted = st.form_submit_button(
            "Verify OTP",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        clean_otp = otp.strip()

        if not clean_otp.isdigit() or len(clean_otp) != 6:
            notify(
                "Please enter a valid 6-digit OTP.",
                "warning",
            )
            return

        try:
            with st.spinner("Verifying OTP..."):
                response = verify_reset_otp(
                    email=email,
                    otp=clean_otp,
                )

        except (APIError, ValueError) as error:
            notify(str(error), "error")
            return

        reset_token = response.get("reset_token", "")

        if not reset_token:
            notify(
                "The server did not return a reset token. "
                "Please try again.",
                "error",
            )
            return

        st.session_state[RESET_TOKEN_KEY] = reset_token
        st.session_state[RESET_STAGE_KEY] = "reset"
        st.rerun()

    action_column, cancel_column = st.columns(2)

    with action_column:
        if st.button(
            "Resend OTP",
            use_container_width=True,
            key="resend_reset_otp",
        ):
            try:
                with st.spinner("Resending OTP..."):
                    resend_otp(
                        email=email,
                        purpose="reset",
                    )

            except (APIError, ValueError) as error:
                notify(str(error), "error")
                return

            notify(
                "A new OTP has been sent to your email.",
                "success",
            )

    with cancel_column:
        if st.button(
            "Cancel",
            use_container_width=True,
            key="cancel_forgot_password_otp",
        ):
            _reset_forgot_password_state()
            st.rerun()


# ==========================================================
# Forgot Password — Step 3: Set New Password
# ==========================================================

def _render_forgot_password_reset_form(
    email: str,
    reset_token: str,
) -> None:
    """Render and process the new-password form."""

    st.info("Choose a new password for your account.")

    with st.form(
        "forgot_password_reset_form",
        clear_on_submit=False,
        border=True,
    ):
        new_password = st.text_input(
            "New Password",
            type="password",
            placeholder="Minimum 8 characters",
        )

        confirm_password = st.text_input(
            "Confirm New Password",
            type="password",
            placeholder="Enter your new password again",
        )

        submitted = st.form_submit_button(
            "Reset Password",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        return

    validation_error = _validate_new_password(
        new_password,
        confirm_password,
    )

    if validation_error:
        notify(validation_error, "warning")
        return

    try:
        with st.spinner("Updating your password..."):
            reset_password(
                email=email,
                reset_token=reset_token,
                new_password=new_password,
            )

    except (APIError, ValueError) as error:
        notify(str(error), "error")
        return

    _reset_forgot_password_state()

    notify(
        "Your password was reset successfully. "
        "Please log in with your new password.",
        "success",
    )

    st.rerun()


# ==========================================================
# Forgot Password — Router
# ==========================================================

def _render_forgot_password_flow() -> None:
    """Render the correct step of the forgot-password flow."""

    stage = st.session_state.get(RESET_STAGE_KEY, "")

    if stage == "otp":
        _render_forgot_password_otp_form(
            st.session_state.get(RESET_EMAIL_KEY, "")
        )
    elif stage == "reset":
        _render_forgot_password_reset_form(
            st.session_state.get(RESET_EMAIL_KEY, ""),
            st.session_state.get(RESET_TOKEN_KEY, ""),
        )
    else:
        _render_forgot_password_email_form()


# ==========================================================
# Additional Login Actions
# ==========================================================

def _render_login_actions() -> None:
    """Render recovery and registration actions."""

    if st.button(
        "Forgot Password?",
        use_container_width=True,
        key="login_forgot_password",
    ):
        st.session_state[RESET_STAGE_KEY] = "email"
        st.rerun()

    render_html(
        """
        <p style="text-align:center;">
            Don't have an account?
        </p>
        """
    )

    if st.button(
        "Create an Account",
        use_container_width=True,
        key="login_create_account",
    ):
        navigate(PAGES["signup"])
        st.rerun()

    st.divider()

    st.button(
        "Continue with Google — Coming Soon",
        use_container_width=True,
        disabled=True,
        key="login_google",
    )


# ==========================================================
# Login Page
# ==========================================================

def render_page() -> None:
    """Render the complete secure Login page."""

    _, theme_column = st.columns([6, 1])

    with theme_column:
        render_theme_toggle(
            key="login_theme_toggle"
        )

    _, content_column, _ = st.columns(
        [1, 1.25, 1],
        gap="large",
    )

    with content_column:
        _render_login_header()

        reset_stage = st.session_state.get(RESET_STAGE_KEY, "")

        if reset_stage:
            _render_forgot_password_flow()
            return

        _render_login_form()

        if not st.session_state.get(
            LOGIN_OTP_EMAIL_KEY,
            "",
        ):
            _render_login_actions()