"""
=========================================================
Aloo Sahayak 2.0
Confidence Service
=========================================================

Calculates a 0-100 confidence percentage from retrieval
quality (reranker scores, source diversity, retrieval
completeness).

FIX: `rerank_conf` previously divided the average reranker
score by a fixed constant (8.0) to squash it into 0-1. That
constant was never calibrated against what this reranker
actually outputs. MiniLM cross-encoder scores are raw,
unbounded logits, not a 0-8 scale — observed real-world
top scores for clearly on-topic queries were only ~1.5-2.9,
meaning even strong retrieval got capped around 20-35%
confidence on this term (which carries 60% of the total
weight), regardless of retrieval quality.

Replaced with a sigmoid, which:
  - Naturally maps any real-valued score into (0, 1)
    without needing a hand-picked scale constant.
  - Correctly handles negative scores (genuinely weak
    matches, like a Q&A-style question with no on-topic
    chunks) as low confidence instead of just "less low".
  - Saturates smoothly instead of hitting a hard 0/1 wall.

RERANK_SCALE controls how sharply the sigmoid saturates.
Lower values -> confidence rises faster with score;
higher values -> more gradual. 1.5 was chosen from the
score ranges actually observed in your logs (roughly -2.5
to +3.0), so that a solidly on-topic top result (score
~1.9-2.9) lands around 75-90% instead of 20-35%, and a
weak/off-topic result (score ~ -2.5) lands around 5-15%.
Adjust if your own logs show a different typical range.
"""

import math


RERANK_SCALE = 1.5


def calculate_confidence(chunks):
    """
    Calculate a confidence percentage (0-100)
    based on retrieval quality.
    """

    if not chunks:
        return 0.0

    # -----------------------------
    # Average reranker score
    # -----------------------------

    rerank_scores = [
        chunk.get("rerank_score", 0)
        for chunk in chunks
    ]

    avg_score = sum(rerank_scores) / len(rerank_scores)

    # Sigmoid normalization to 0-1, calibrated against this
    # reranker's real score distribution (see module docstring)
    # instead of a fixed, miscalibrated linear divisor.
    rerank_conf = 1 / (1 + math.exp(-avg_score / RERANK_SCALE))

    # -----------------------------
    # Source diversity
    # -----------------------------

    unique_sources = len(
        set(
            chunk["source"]
            for chunk in chunks
        )
    )

    source_conf = min(unique_sources / 5, 1)

    # -----------------------------
    # Retrieval completeness
    # -----------------------------

    retrieval_conf = min(len(chunks) / 5, 1)

    # -----------------------------
    # Weighted confidence
    # -----------------------------

    confidence = (
        0.60 * rerank_conf
        + 0.25 * source_conf
        + 0.15 * retrieval_conf
    )

    return round(confidence * 100, 1)