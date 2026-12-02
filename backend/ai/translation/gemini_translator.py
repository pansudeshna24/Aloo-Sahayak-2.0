import os
import google.generativeai as genai

from dotenv import load_dotenv

load_dotenv()

genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")
)

model = genai.GenerativeModel(
    "gemini-2.5-flash"
)


def translate_to_english(text: str) -> str:
    """
    Translate any language into English.
    """

    prompt = f"""
Translate the following text into natural English.

Return ONLY the translated sentence.

Text:
{text}
"""

    response = model.generate_content(prompt)

    return response.text.strip()


def translate_from_english(
        text: str,
        target_language: str
) -> str:
    """
    Translate English answer back into user's language.
    """

    if target_language == "en":
        return text

    prompt = f"""
Translate the following English text into {target_language}.

Return ONLY the translated answer.

Text:
{text}
"""

    response = model.generate_content(prompt)

    return response.text.strip()