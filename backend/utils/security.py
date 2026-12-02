import re
import html


def sanitize_input(text: str):

    """
    Remove dangerous whitespace
    and sanitize HTML characters
    """

    text = text.strip()

    text = html.escape(text)

    return text


def validate_password(password: str):

    """
    Password Rules:
    - Minimum 8 characters
    - At least 1 uppercase letter
    - At least 1 lowercase letter
    - At least 1 number
    - At least 1 special character
    """

    if len(password) < 8:

        return False, (
            "Password must be at least "
            "8 characters long"
        )

    if not re.search(r"[A-Z]", password):

        return False, (
            "Password must contain "
            "at least one uppercase letter"
        )

    if not re.search(r"[a-z]", password):

        return False, (
            "Password must contain "
            "at least one lowercase letter"
        )

    if not re.search(r"[0-9]", password):

        return False, (
            "Password must contain "
            "at least one number"
        )

    if not re.search(

        r"[!@#$%^&*(),.?\":{}|<>]",

        password
    ):

        return False, (
            "Password must contain "
            "at least one special character"
        )

    # Block common weak passwords
    common_passwords = [

        "password123",

        "admin123",

        "12345678",

        "qwerty123"
    ]

    if password.lower() in common_passwords:

        return False, (
            "Password is too common"
        )

    return True, "Valid Password"