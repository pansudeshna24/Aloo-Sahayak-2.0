from backend.services.rag_service import rag_chat

queries = [

    "How to control late blight?",

    "Symptoms of black scurf?",

    "What causes soft rot?",

    "आलू में ब्राउन रॉट रोग का नियंत्रण कैसे करें?",

    "আলুর ব্লাইট রোগ কিভাবে নিয়ন্ত্রণ করবো?"

]

for q in queries:

    print("\n" + "="*80)

    print(q)

    print("="*80)

    result = rag_chat(q)

    print("\nANSWER\n")

    print(result["answer"])

    print("\nSOURCES")

    for s in result["sources"]:

        print("-", s)

    print("\nConfidence")

    print(result["confidence"])