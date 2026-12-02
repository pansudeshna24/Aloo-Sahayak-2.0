import pickle
from rank_bm25 import BM25Okapi

with open("data/multilingual/chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

tokenized_docs = [
    chunk["text"].lower().split()
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_docs)

print("BM25 Loaded")