"""Ordered document IDs in, per-query measures out. Ranks start at one."""
from math import isfinite, log2
from statistics import fmean


def ordered(scores):
    """Use lexical ID order for equal scores, independent of insertion order."""
    if any(not isinstance(d, str) or not d or not isfinite(s) for d, s in scores.items()):
        raise ValueError("Expected nonempty string IDs and finite scores")
    return sorted(scores, key=lambda d: (-scores[d], d))


def dcg(grades, gain="linear"):
    if gain not in ("linear", "exponential"):
        raise ValueError("Unknown gain")
    total = 0.0
    for i, g in enumerate(grades, 1):
        if type(g) is not int or not 0 <= g <= 30:
            raise ValueError("Use integer grades from 0 to 30")
        total += (g if gain == "linear" else 2**g - 1) / log2(i + 1)
    return total


def measure(ranking, qrels, k, *, threshold=1, gain="linear", denominator="all"):
    """RR and AP are truncated at k. Pass the full list length for uncut scores."""
    if type(k) is not int or k < 1 or type(threshold) is not int or threshold < 1:
        raise ValueError("Positive integer cutoff and threshold required")
    if denominator not in ("all", "capped"):
        raise ValueError("Unknown AP denominator")
    if not isinstance(qrels, dict) or not isinstance(ranking, (list, tuple)):
        raise ValueError("Supply a judgement dictionary and ordered list")
    if any(not isinstance(d, str) or not d for d in [*ranking, *qrels]):
        raise ValueError("Nonempty string IDs required")
    if len(set(ranking)) != len(ranking):
        raise ValueError("Duplicate document")
    dcg(qrels.values(), gain)  # validate even grades outside the cutoff
    grades = [qrels.get(d, 0) for d in ranking[:k]]
    hits = [i for i, g in enumerate(grades, 1) if g >= threshold]
    relevant = sum(g >= threshold for g in qrels.values())
    divisor = relevant if denominator == "all" else min(k, relevant)
    value = dcg(grades, gain)
    ideal = dcg(sorted(qrels.values(), reverse=True)[:k], gain)
    return dict(precision=len(hits)/k, recall=len(hits)/relevant if relevant else 0.,
                hit=int(bool(hits)), rr=1/hits[0] if hits else 0.,
                ap=sum(j/i for j, i in enumerate(hits, 1))/divisor if divisor else 0.,
                dcg=value, ndcg=value/ideal if ideal else 0.)


def macro(rows):
    """Mean RR, AP and hit give MRR, MAP and hit rate respectively."""
    if not rows or any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError("Need matching, nonempty query rows")
    return {key: fmean(row[key] for row in rows) for key in rows[0]}


def evaluate(rankings, judgements, cutoffs=(1, 3, 5, 10, 100), **options):
    if rankings.keys() != judgements.keys() or not judgements or not cutoffs:
        raise ValueError("Explicit rankings and judgements required for every query")
    return {q: {f"{name}@{k}": x for k in cutoffs
                for name, x in measure(rankings[q], judgements[q], k, **options).items()}
            for q in sorted(judgements)}


def bootstrap(rows, other=None, *, seed=42, samples=10_000):
    """Query percentile intervals for means or paired first-minus-second differences."""
    import numpy as np
    if other is not None and rows.keys() != other.keys():
        raise ValueError("Paired systems must use identical query IDs")
    keys = list(macro(list(rows.values())))
    ids = sorted(rows)
    def matrix(table):
        if any(row.keys() != set(keys) for row in table.values()):
            raise ValueError("Inconsistent metrics")
        return np.array([[table[q][key] for key in keys] for q in ids], dtype=float)
    values = matrix(rows)
    if other is not None:
        values -= matrix(other)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, samples, 100):
        indices = rng.integers(len(ids), size=(min(100, samples-start), len(ids)))
        means.append(values[indices].mean(axis=1))
    bounds = np.percentile(np.vstack(means), [2.5, 97.5], axis=0)
    return dict(zip(keys, bounds.T.tolist()))
