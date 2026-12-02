from backend.utils.language_detector import detect_language

print(detect_language("How to control late blight?"))
print(detect_language("आलू में झुलसा रोग का नियंत्रण कैसे करें?"))
print(detect_language("আলুর ব্লাইট রোগ কিভাবে নিয়ন্ত্রণ করবো?"))