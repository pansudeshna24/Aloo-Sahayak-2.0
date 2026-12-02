import os
import requests

from dotenv import load_dotenv

load_dotenv()

RECAPTCHA_SECRET_KEY = os.getenv(
    "RECAPTCHA_SECRET_KEY"
)


def verify_captcha(captcha_response: str):

    if not captcha_response:

        return False

    url = (
        "https://www.google.com/"
        "recaptcha/api/siteverify"
    )

    payload = {

        "secret": RECAPTCHA_SECRET_KEY,

        "response": captcha_response
    }

    try:

        response = requests.post(

            url,

            data=payload,

            timeout=10
        )

        result = response.json()

        return result.get("success", False)

    except Exception as e:

        print(f"Captcha Error: {e}")

        return False