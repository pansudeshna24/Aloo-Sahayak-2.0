import pickle

with open("data/multilingual/chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

keywords = [
    "brown rot",
    "ralstonia",
    "ralstonia solanacearum",
    "bacterial wilt"
]

count = 0

for chunk in chunks:

    text = chunk["text"].lower()

    if any(keyword in text for keyword in keywords):

        count += 1

        print("=" * 80)
        print("Source:", chunk["source"])
        print()
        print(chunk["text"][:600])

print("\n")
print("Total Matching Chunks:", count)