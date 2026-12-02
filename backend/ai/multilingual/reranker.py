from sentence_transformers import CrossEncoder

print("Loading MiniLM Reranker...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

print("MiniLM Loaded Successfully!")