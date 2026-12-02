import faiss

index = faiss.read_index(
    "data/multilingual/index_bgem3.faiss"
)

print("FAISS Loaded Successfully!")
print("Total Vectors:", index.ntotal)