"""
=========================================================
Aloo Sahayak 2.0
Password Hash Utility
=========================================================

Handles secure password hashing and verification.

Author : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from typing import Optional

from passlib.context import CryptContext


# ==========================================================
# Password Hashing Configuration
# ==========================================================

pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto"
)


# ==========================================================
# Hash Password
# ==========================================================

def hash_password(password: str) -> Optional[str]:
    """
    Hash a plain-text password using bcrypt.

    Returns:
        str  -> hashed password
        None -> if hashing fails
    """

    try:

        if password is None:
            raise ValueError("Password cannot be None.")

        password = password.strip()

        if password == "":
            raise ValueError("Password cannot be empty.")

        # bcrypt supports only first 72 bytes.
        # Most normal passwords are much shorter.
        # Reject extremely long passwords clearly.
        if len(password.encode("utf-8")) > 72:
            raise ValueError(
                "Password is too long for bcrypt "
                "(maximum 72 UTF-8 bytes)."
            )

        return pwd_context.hash(password)

    except Exception as e:

        print(f"[Password Hash Error] {e}")

        return None


# ==========================================================
# Verify Password
# ==========================================================

def verify_password(
    plain_password: str,
    hashed_password: str,
) -> bool:
    """
    Verify a plain password against a bcrypt hash.

    Returns:
        True  -> password matches
        False -> invalid password/hash
    """

    try:

        if not plain_password:
            return False

        if not hashed_password:
            return False

        return pwd_context.verify(
            plain_password.strip(),
            hashed_password,
        )

    except Exception as e:

        print(f"[Password Verify Error] {e}")

        return False


# ==========================================================
# Check Password Hash
# ==========================================================

def is_password_hash_valid(
    hashed_password: str,
) -> bool:
    """
    Validate that a stored password hash
    looks like a bcrypt hash.
    """

    try:

        if not hashed_password:
            return False

        return pwd_context.identify(
            hashed_password
        ) == "bcrypt"

    except Exception:

        return False


# ==========================================================
# Rehash Check
# ==========================================================

def needs_rehash(
    hashed_password: str,
) -> bool:
    """
    Returns True if password should be rehashed
    with newer bcrypt settings.
    """

    try:

        return pwd_context.needs_update(
            hashed_password
        )

    except Exception:

        return False