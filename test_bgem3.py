from sentence_transformers import SentenceTransformer

print("Loading BGE-M3...")

model = SentenceTransformer("BAAI/bge-m3")

print("Model Loaded Successfully!")

embedding = model.encode(
    "How to control late blight?",
    normalize_embeddings=True
)

print("Embedding Shape:", embedding.shape)