"""
=========================================================
Aloo Sahayak 2.0
Forgot Password Page
=========================================================

Dedicated page for the password reset flow:

    Enter Email
        -> Send OTP
        -> Enter OTP
        -> Verify OTP
        -> Enter New Password / Confirm Password
        -> Reset Password
        -> Go to Login

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import re

import streamlit as st

from components.navbar import render_logo
from components.theme_toggle import render_theme_toggle
from services.api import APIError
from services.auth import (
    request_password_reset,
    resend_otp,
    reset_password,
    verify_reset_otp,
)
from utils.constants import (
    APP_NAME,
    APP_SUBTITLE,
    PAGES,
)
from utils.helpers import notify, render_html
from utils.session import navigate


# ==========================================================
# Page State
# ==========================================================

# Stage progression: "email" -> "otp" -> "reset" -> "success"
STAGE_KEY = "forgot_password_stage"
EMAIL_KEY = "forgot_password_email"
TOKEN_KEY = "forgot_password_reset_token"

DEFAULT_STAGE = "email"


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


def _reset_state() -> None:
    """Clear all forgot-password session state."""

    st.session_state[STAGE_KEY] = DEFAULT_STAGE
    st.session_state[EMAIL_KEY] = ""
    st.session_state[TOKEN_KEY] = ""


def _get_stage() -> str:
    """Return the current stage, defaulting to the first step."""

    return st.session_state.get(STAGE_KEY, DEFAULT_STAGE) or DEFAULT_STAGE


# ==========================================================
# Page Header
# ==========================================================

def _render_header() -> None:
    """Render the Forgot Password page logo and heading."""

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
                Reset Your Password
            </h3>

            <p style="margin:0; opacity:0.7;">
                We'll help you get back into your account.
            </p>
        </div>
        """
    )


# ==========================================================
# Step 1 — Enter Email / Send OTP
# ==========================================================

def _render_email_step() -> None:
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

        st.session_state[EMAIL_KEY] = clean_email
        st.session_state[STAGE_KEY] = "otp"
        st.rerun()

    if st.button(
        "Back to Login",
        use_container_width=True,
        key="forgot_password_back_to_login",
    ):
        _reset_state()
        navigate(PAGES["login"])
        st.rerun()


# ==========================================================
# Step 2 — Enter OTP / Verify OTP
# ==========================================================

def _render_otp_step(email: str) -> None:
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

        st.session_state[TOKEN_KEY] = reset_token
        st.session_state[STAGE_KEY] = "reset"
        st.rerun()

    resend_column, back_column = st.columns(2)

    with resend_column:
        if st.button(
            "Resend OTP",
            use_container_width=True,
            key="forgot_password_resend_otp",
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

    with back_column:
        if st.button(
            "Use a Different Email",
            use_container_width=True,
            key="forgot_password_change_email",
        ):
            st.session_state[STAGE_KEY] = "email"
            st.session_state[EMAIL_KEY] = ""
            st.rerun()


# ==========================================================
# Step 3 — Enter New Password / Confirm Password / Reset
# ==========================================================

def _render_reset_step(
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

    st.session_state[STAGE_KEY] = "success"
    st.rerun()


# ==========================================================
# Step 4 — Success / Go to Login
# ==========================================================

def _render_success_step() -> None:
    """Render the confirmation screen after a successful reset."""

    st.success(
        "Your password was reset successfully. "
        "Please log in with your new password."
    )

    if st.button(
        "Go to Login",
        type="primary",
        use_container_width=True,
        key="forgot_password_go_to_login",
    ):
        _reset_state()
        navigate(PAGES["login"])
        st.rerun()


# ==========================================================
# Stage Router
# ==========================================================

def _render_current_stage() -> None:
    """Render the form for the current stage of the flow."""

    stage = _get_stage()
    email = st.session_state.get(EMAIL_KEY, "")
    reset_token = st.session_state.get(TOKEN_KEY, "")

    if stage == "otp" and email:
        _render_otp_step(email)
    elif stage == "reset" and email and reset_token:
        _render_reset_step(email, reset_token)
    elif stage == "success":
        _render_success_step()
    else:
        _render_email_step()


# ==========================================================
# Forgot Password Page
# ==========================================================

def render_page() -> None:
    """Render the complete Forgot Password page."""

    _, theme_column = st.columns([6, 1])

    with theme_column:
        render_theme_toggle(
            key="forgot_password_theme_toggle"
        )

    _, content_column, _ = st.columns(
        [1, 1.25, 1],
        gap="large",
    )

    with content_column:
        _render_header()
        _render_current_stage()