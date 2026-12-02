from backend.ai.multilingual.multilingual_retrieval import retrieve

results = retrieve(
    "How to control late blight?"
)

for i, r in enumerate(results, 1):

    print("\n")
    print("=" * 50)

    print(f"Result {i}")

    print("=" * 50)

    print("Source:", r["source"])

    print("Score:", r["rerank_score"])

    print(r["text"][:500])