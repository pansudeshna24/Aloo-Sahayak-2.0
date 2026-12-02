import random

from datetime import datetime, timedelta

from backend.services.email_service import send_otp_email


otp_store = {}


def normalize_email(email: str) -> str:
    return email.strip().lower()


def generate_otp():
    return str(
        random.randint(100000, 999999)
    )


async def send_otp(email: str):
    clean_email = normalize_email(email)

    print("=" * 50)
    print("SEND OTP FUNCTION")
    print("OTP EMAIL RECEIVED:", repr(email))
    print("NORMALIZED EMAIL:", clean_email)

    otp = generate_otp()

    otp_store[clean_email] = {
        "otp": otp,
        "expires": datetime.utcnow() + timedelta(minutes=5)
    }

    print("GENERATED OTP:", otp)
    print("OTP STORE CONTENT:")
    print(otp_store)
    print("=" * 50)

    await send_otp_email(
        email=clean_email,
        otp=otp
    )


def verify_otp(email: str, entered_otp: str):
    clean_email = normalize_email(email)
    clean_otp = entered_otp.strip()

    print("=" * 50)
    print("VERIFY OTP FUNCTION")
    print("EMAIL RECEIVED:", repr(email))
    print("NORMALIZED EMAIL:", clean_email)
    print("USER OTP:", clean_otp)

    if clean_email in otp_store:
        print("STORED OTP:", otp_store[clean_email]["otp"])
    else:
        print("EMAIL NOT FOUND IN OTP STORE")

    print("CURRENT OTP STORE:", otp_store)
    print("=" * 50)

    data = otp_store.get(clean_email)

    if not data:
        print("OTP NOT FOUND")
        return False, "OTP Not Found"

    if datetime.utcnow() > data["expires"]:
        del otp_store[clean_email]
        print("OTP EXPIRED")
        return False, "OTP Expired"

    if data["otp"] != clean_otp:
        print("OTP MISMATCH")
        return False, "Invalid OTP"

    del otp_store[clean_email]

    print("OTP VERIFIED SUCCESSFULLY")

    return True, "OTP Verified Successfully"