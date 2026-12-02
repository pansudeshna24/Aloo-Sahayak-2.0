from backend.services.multilingual_service import multilingual_search


queries = [
    "How to manage brown rot?",
    "Symptoms of black scurf?",
    "What causes soft rot?",
    "आलू में ब्राउन रॉट रोग का नियंत्रण कैसे करें?"
]


for query in queries:

    print("\n" + "=" * 80)
    print("QUERY:", query)
    print("=" * 80)

    result = multilingual_search(query)

    print("\nDetected Language:", result["language"])

    for i, chunk in enumerate(
            result["chunks"],
            start=1):

        print("\n")
        print("-" * 60)

        print(f"Result {i}")

        print("Source:", chunk["source"])

        print("Score:", chunk["rerank_score"])

        print("Preview:")

        print(chunk["text"][:300])

        print("-" * 60)