from backend.services.multilingual_service import multilingual_search

query = "आलू में ब्राउन रॉट रोग का नियंत्रण कैसे करें?"

result = multilingual_search(query)

print("\nDetected Language:")
print(result["language"])

print("\nTranslated Query:")
print(result["translated_query"])

print("\nRetrieved Sources:\n")

for chunk in result["chunks"]:

    print(chunk["source"])