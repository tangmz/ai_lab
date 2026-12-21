"""Reciprocal rank fusion using only the Python standard library."""
from math import fsum, isfinite


def fuse(rankings, *, k=60, depth=100, limit=100, weights=None):
    """Return (document ID, total, contributions in input order) triples.

    Inputs are ordered lists of unique, non-empty string IDs. Reject duplicates
    even below depth. Ignore zero-weight lists after validation. No backfill.
    """
    if not isinstance(rankings, (list, tuple)) or not rankings:
        raise ValueError("Supply at least one ranked list")
    if type(k) is not int or k < 0:
        raise ValueError("Use a non-negative integer rank constant")
    if any(type(x) is not int or x < 1 for x in (depth, limit)):
        raise ValueError("Depth and output size must be positive integers")
    n = len(rankings)
    if weights is None:
        weights = [1.] * n
    if (not isinstance(weights, (list, tuple)) or len(weights) != n or
            any(type(w) not in (int, float) or not isfinite(w) or w < 0 for w in weights)
            or not any(weights)):
        raise ValueError("Supply one finite non-negative weight per list, at least one positive")
    parts = {}
    for j, (ids, weight) in enumerate(zip(rankings, weights)):
        if not isinstance(ids, (list, tuple)) or any(not isinstance(d, str) or not d for d in ids):
            raise ValueError("Expected a list of non-empty document IDs")
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate document in one list")
        if weight:
            for rank, doc in enumerate(ids[:depth], 1):
                if doc not in parts:
                    parts[doc] = [0.] * n
                parts[doc][j] = weight / (k + rank)
    rows = [(doc, fsum(values), values) for doc, values in parts.items()]
    return sorted(rows, key=lambda row: (-row[1], row[0]))[:limit]
