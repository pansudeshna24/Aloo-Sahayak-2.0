"""
=========================================================
Aloo Sahayak 2.0
Signup Page
=========================================================

Provides registration and OTP verification.

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

import re

import streamlit as st

from components.navbar import render_logo
from components.theme_toggle import render_theme_toggle
from services.api import APIError
from services.auth import register_user, resend_otp, verify_otp
from utils.constants import (
    APP_NAME,
    APP_SUBTITLE,
    PAGES,
)
from utils.helpers import notify, render_html
from utils.session import navigate


# ==========================================================
# Local Signup State Keys
# ==========================================================

PENDING_EMAIL_KEY = "signup_pending_email"
SIGNUP_COMPLETE_KEY = "signup_complete"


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


def _normalize_phone(phone: str) -> str:
    """Remove formatting from a phone number."""

    return re.sub(r"[\s()+-]", "", phone)


def _validate_phone(phone: str) -> bool:
    """Return whether a phone contains 10–15 digits."""

    normalized_phone = _normalize_phone(phone)

    return (
        normalized_phone.isdigit()
        and 10 <= len(normalized_phone) <= 15
    )


def _validate_signup_form(
    full_name: str,
    email: str,
    phone: str,
    password: str,
    confirm_password: str,
) -> str | None:
    """Validate registration values."""

    if len(full_name.strip()) < 2:
        return "Please enter a valid full name."

    if not _validate_email(email):
        return "Please enter a valid email address."

    if not _validate_phone(phone):
        return (
            "Please enter a valid phone number "
            "containing 10–15 digits."
        )

    if len(password) < 8:
        return (
            "Password must contain at least 8 characters."
        )

    if not re.search(r"[A-Za-z]", password):
        return (
            "Password must contain at least one letter."
        )

    if not re.search(r"\d", password):
        return (
            "Password must contain at least one number."
        )

    if password != confirm_password:
        return "Passwords do not match."

    return None


# ==========================================================
# Header
# ==========================================================

def _render_signup_header() -> None:
    """Render the Signup heading."""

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
                Create Your Account
            </h3>

            <p style="margin:0; opacity:0.7;">
                Register and verify your email to continue.
            </p>
        </div>
        """
    )


# ==========================================================
# Registration Form
# ==========================================================

def _render_registration_form() -> None:
    """Render and process the initial registration form."""

    with st.form(
        "signup_form",
        clear_on_submit=False,
        border=True,
    ):
        full_name = st.text_input(
            "Full Name",
            placeholder="Enter your full name",
        )

        email = st.text_input(
            "Email Address",
            placeholder="farmer@example.com",
        )

        phone = st.text_input(
            "Phone Number",
            placeholder="+91 98765 43210",
        )

        password = st.text_input(
            "Password",
            type="password",
            placeholder="Minimum 8 characters",
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password",
            placeholder="Enter your password again",
        )

        accepted_terms = st.checkbox(
            "I agree to the Terms of Service "
            "and Privacy Policy."
        )

        submitted = st.form_submit_button(
            "Send Verification OTP",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        return

    clean_name = full_name.strip()
    clean_email = email.strip().lower()
    clean_phone = _normalize_phone(phone)

    validation_error = _validate_signup_form(
        full_name=clean_name,
        email=clean_email,
        phone=clean_phone,
        password=password,
        confirm_password=confirm_password,
    )

    if validation_error:
        notify(validation_error, "warning")
        return

    if not accepted_terms:
        notify(
            "Please accept the Terms of Service "
            "and Privacy Policy.",
            "warning",
        )
        return

    try:
        with st.spinner("Sending verification OTP..."):
            register_user(
                full_name=clean_name,
                email=clean_email,
                phone=clean_phone,
                password=password,
            )

    except (APIError, ValueError) as error:
        notify(str(error), "error")
        return

    st.session_state[PENDING_EMAIL_KEY] = clean_email
    st.session_state[SIGNUP_COMPLETE_KEY] = False

    st.rerun()


# ==========================================================
# OTP Verification
# ==========================================================

def _render_otp_form(email: str) -> None:
    """Render and process OTP verification."""

    st.success(
        f"A verification OTP was sent to {email}."
    )

    st.info(
        "Enter the newest OTP before it expires. "
        "Check your email inbox and spam folder."
    )

    with st.form(
        "signup_otp_form",
        clear_on_submit=False,
        border=True,
    ):
        otp = st.text_input(
            "Verification OTP",
            placeholder="Enter the 6-digit OTP",
            max_chars=6,
        )

        verify_submitted = st.form_submit_button(
            "Verify OTP and Create Account",
            type="primary",
            use_container_width=True,
        )

    if verify_submitted:
        clean_otp = otp.strip()

        if not clean_otp.isdigit() or len(clean_otp) != 6:
            notify(
                "Please enter a valid 6-digit OTP.",
                "warning",
            )
            return

        try:
            with st.spinner("Verifying OTP..."):
                verify_otp(
                    email=email,
                    otp=clean_otp,
                )

        except (APIError, ValueError) as error:
            notify(str(error), "error")
            return

        st.session_state[PENDING_EMAIL_KEY] = ""
        st.session_state[SIGNUP_COMPLETE_KEY] = True
        st.rerun()

    resend_column, restart_column = st.columns(2)

    with resend_column:
        if st.button(
            "Resend OTP",
            use_container_width=True,
            key="signup_resend_otp",
        ):
            try:
                with st.spinner("Resending OTP..."):
                    resend_otp(
                        email=email,
                        purpose="signup",
                    )

            except (APIError, ValueError) as error:
                notify(str(error), "error")
                return

            notify(
                "A new OTP has been sent to your email.",
                "success",
            )

    with restart_column:
        if st.button(
            "Use a Different Email",
            use_container_width=True,
            key="signup_restart",
        ):
            st.session_state[PENDING_EMAIL_KEY] = ""
            st.session_state[SIGNUP_COMPLETE_KEY] = False
            st.rerun()


# ==========================================================
# Successful Verification
# ==========================================================

def _render_signup_success() -> None:
    """Render successful account creation."""

    st.success(
        "Your email was verified and your account "
        "was created successfully."
    )

    if st.button(
        "Continue to Login",
        type="primary",
        use_container_width=True,
        key="signup_continue_login",
    ):
        st.session_state[SIGNUP_COMPLETE_KEY] = False
        navigate(PAGES["login"])
        st.rerun()


# ==========================================================
# Login Navigation
# ==========================================================

def _render_login_link() -> None:
    """Render navigation for existing users."""

    render_html(
        """
        <p style="text-align:center;">
            Already have an account?
        </p>
        """
    )

    if st.button(
        "Go to Login",
        use_container_width=True,
        key="signup_go_to_login",
    ):
        navigate(PAGES["login"])
        st.rerun()


# ==========================================================
# Signup Page
# ==========================================================

def render_page() -> None:
    """Render registration or OTP verification."""

    _, theme_column = st.columns([6, 1])

    with theme_column:
        render_theme_toggle(
            key="signup_theme_toggle"
        )

    _, content_column, _ = st.columns(
        [1, 1.25, 1],
        gap="large",
    )

    with content_column:
        _render_signup_header()

        if st.session_state.get(
            SIGNUP_COMPLETE_KEY,
            False,
        ):
            _render_signup_success()
            return

        pending_email = st.session_state.get(
            PENDING_EMAIL_KEY,
            "",
        )

        if pending_email:
            _render_otp_form(pending_email)
        else:
            _render_registration_form()
            _render_login_link()