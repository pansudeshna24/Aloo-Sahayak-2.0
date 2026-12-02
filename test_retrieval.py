from backend.ai.multilingual.multilingual_retrieval import retrieve

query = "How to control late blight?"

results = retrieve(
    query,
    k=5
)

print("\nQuery:")
print(query)

for i, r in enumerate(results):

    print("\n")
    print("="*50)
    print(f"Result {i+1}")
    print("="*50)

    print(r)