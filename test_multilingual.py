from backend.services.multilingual_service import multilingual_search

query = "आलू में लेट ब्लाइट रोग का नियंत्रण कैसे करें?"

result = multilingual_search(query)

print(result["language"])

for chunk in result["chunks"]:
    print("\n")
    print(chunk)