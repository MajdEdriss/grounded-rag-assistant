"""Minimal evaluation helpers. "Accuracy" without measurement is just a claim.

This starts with retrieval quality (recall@k). Generation metrics
(faithfulness, answer-relevance) come later. See docs/concepts.md section E.
"""

from __future__ import annotations

from collections.abc import Iterable


def recall_at_k(retrieved_ids: Iterable[int], relevant_ids: Iterable[int]) -> float:
    """Fraction of the relevant chunks that appear in the retrieved set.

    Example: if 2 chunks are truly relevant and 1 of them is in top-k,
    recall@k = 0.5. Returns 1.0 when there is nothing relevant to find
    (vacuously perfect), which keeps averaging over a dataset well-defined.
    """
    relevant = set(relevant_ids)
    if not relevant:
        return 1.0
    hits = relevant & set(retrieved_ids)
    return len(hits) / len(relevant)
