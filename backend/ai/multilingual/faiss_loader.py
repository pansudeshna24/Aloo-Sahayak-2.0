import os
import faiss
import pickle

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.dirname(__file__)
        )
    )
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "multilingual"
)

INDEX_PATH = os.path.join(
    DATA_DIR,
    "index_bgem3.faiss"
)

CHUNKS_PATH = os.path.join(
    DATA_DIR,
    "chunks.pkl"
)

METADATA_PATH = os.path.join(
    DATA_DIR,
    "metadata.pkl"
)

index = faiss.read_index(INDEX_PATH)

with open(CHUNKS_PATH, "rb") as f:
    chunks = pickle.load(f)

with open(METADATA_PATH, "rb") as f:
    metadata = pickle.load(f)

print("BGE-M3 FAISS Loaded")
print(f"Chunks: {len(chunks)}")