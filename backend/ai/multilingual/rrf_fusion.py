def rrf_fusion(
        dense_results,
        sparse_results,
        k=60):

    scores = {}

    for rank, idx in enumerate(dense_results):
        scores[idx] = scores.get(idx, 0) + 1/(k+rank)

    for rank, idx in enumerate(sparse_results):
        scores[idx] = scores.get(idx, 0) + 1/(k+rank)

    ranked = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return [idx for idx, _ in ranked]