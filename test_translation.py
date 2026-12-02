from backend.ai.translation.gemini_translator import (
    translate_to_english,
    translate_from_english
)

text = "आलू में ब्राउन रॉट रोग का नियंत्रण कैसे करें?"

english = translate_to_english(text)

print("\nEnglish:\n")
print(english)

print("\nHindi:\n")

print(
    translate_from_english(
        english,
        "hi"
    )
)