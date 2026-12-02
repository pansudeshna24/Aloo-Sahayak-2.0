import numpy as np

from .bgem3_loader import encode_query
from .faiss_loader import index, chunks
from .bm25_loader import bm25
from .rrf_fusion import rrf_fusion
from .reranker import reranker


def retrieve(
        query,
        language="en",
        faiss_k=20,
        bm25_k=20,
        final_k=5):

    # ==========================================
    # BGE-M3 Dense Retrieval
    # ==========================================

    query_embedding = encode_query(query)

    query_embedding = np.array(
        [query_embedding],
        dtype=np.float32
    )

    _, faiss_ids = index.search(
        query_embedding,
        faiss_k
    )

    dense_results = [
        int(idx)
        for idx in faiss_ids[0]
        if idx < len(chunks)
    ]

    # ==========================================
    # English Queries
    # Hybrid Retrieval (FAISS + BM25)
    # ==========================================

    if language == "en":

        tokenized_query = query.lower().split()

        bm25_scores = bm25.get_scores(
            tokenized_query
        )

        bm25_ids = np.argsort(
            bm25_scores
        )[::-1][:bm25_k]

        sparse_results = [
            int(idx)
            for idx in bm25_ids
        ]

        candidate_ids = rrf_fusion(
            dense_results,
            sparse_results
        )

        candidate_ids = candidate_ids[:15]

        print("\nMode: Hybrid Retrieval")

    # ==========================================
    # Multilingual Queries
    # Dense Retrieval Only
    # ==========================================

    else:

        candidate_ids = dense_results[:15]

        print(
            f"\nMode: Multilingual Dense Retrieval ({language})"
        )

    # ==========================================
    # Candidate Chunks
    # ==========================================

    candidate_chunks = [
        chunks[idx]
        for idx in candidate_ids
    ]

    # ==========================================================
    # DEBUG: Print Results BEFORE CrossEncoder Reranking
    # ==========================================================

    print("\n" + "=" * 80)
    print("TOP CANDIDATES BEFORE RERANK")
    print("=" * 80)

    for i, chunk in enumerate(candidate_chunks[:10], start=1):

        print(f"\nCandidate {i}")

        print("Source:", chunk["source"])

        preview = chunk["text"][:250].replace("\n", " ")

        print("Preview:", preview)

        print("-" * 60)

    # ==========================================
    # CrossEncoder Re-Ranking
    # ==========================================

    pairs = [
        (
            query,
            chunk["text"]
        )
        for chunk in candidate_chunks
    ]

    rerank_scores = reranker.predict(
        pairs
    )

    ranked = sorted(
        zip(candidate_chunks, rerank_scores),
        key=lambda x: x[1],
        reverse=True
    )

    # ==========================================================
    # DEBUG: Print Results AFTER Reranking
    # ==========================================================

    print("\n" + "=" * 80)
    print("TOP RESULTS AFTER RERANK")
    print("=" * 80)

    final_results = []

    for rank, (chunk, score) in enumerate(ranked[:final_k], start=1):

        item = chunk.copy()

        item["rerank_score"] = float(score)

        final_results.append(item)

        print(f"\nRank {rank}")

        print("Source:", item["source"])

        print("Score:", round(float(score), 4))

        preview = item["text"][:250].replace("\n", " ")

        print("Preview:", preview)

        print("-" * 60)

    return final_results