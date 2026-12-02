import pickle

with open(
    "data/multilingual/chunks.pkl",
    "rb"
) as f:
    chunks = pickle.load(f)

print("Total Chunks:", len(chunks))

print("\nFirst Chunk:\n")
print(chunks[0])