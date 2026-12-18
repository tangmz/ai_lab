"""Exact CPU retrieval and paired analysis. Run as a module from the repository root."""
from collections import Counter, defaultdict
import json
from math import log1p
from pathlib import Path
import pickle
from time import perf_counter as clock

import numpy as np
import psutil
from sklearn.metrics.pairwise import cosine_similarity

from .analysis import analyse, paired, KEYS, macro
from .encode_corpus import CACHE, ARCHIVE, load, load_model, encode, read, evaluate, WIDTH, OVERLAP
from ..retrieval_evaluation.evaluate import SHA, tokens, retrieve
from ..retrieval_evaluation.metrics import ordered

OUT = Path(__file__).parent / "results"


def save(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT / (name+".json")).write_text(json.dumps(data, allow_nan=False,
        indent=None if name == "per_query_metrics" else 2)+"\n", encoding="utf8")


def index(docs):
    """Split 01.03 retrieve into timed stages. Verify the full top 100 below."""
    postings = defaultdict(list)
    lengths = {}
    for d, text in docs.items():
        counts = Counter(tokens(text))
        lengths[d] = sum(counts.values())
        for term, f in counts.items():
            postings[term].append((d, f))
    avg = sum(lengths.values())/len(docs)
    return postings, {d: 1.2*(1-.75+.75*n/avg) for d, n in lengths.items()}


def lexical(idx, text):
    postings, penalty = idx
    scores = dict.fromkeys(penalty, 0.)
    for term in dict.fromkeys(tokens(text)):
        matches = postings.get(term, [])
        df = len(matches)
        weight = log1p((len(scores)-df+.5)/(df+.5))
        for d, f in matches:
            scores[d] += weight*f*(1.2+1)/(f+penalty[d])
    return ordered(scores)[:100]


def top(scores, ids, tie):
    return [ids[i] for i in np.lexsort((tie, -scores))[:100]]


def stats(seconds):
    return dict(zip(("median_ms", "p95_ms"), (1000*np.percentile(seconds, [50, 95])).tolist()))


def timed_lex(docs, qs):
    start = clock()
    idx = index(docs)
    cost = dict(build_s=clock()-start, bytes=len(pickle.dumps(idx, protocol=5)))
    for text in list(qs.values())[:5]:
        lexical(idx, text)
    latency, ranks = [], {}
    for q, text in qs.items():
        start = clock()
        ranks[q] = lexical(idx, text)
        latency.append(clock()-start)
    cost.update(total=stats(latency))
    assert ranks == retrieve(docs, qs)
    return ranks, cost


def timed_dense(model, matrix, ids, starts, qs):
    tie = np.argsort(np.argsort(ids))
    def search(vec):
        scores = matrix @ vec
        if starts is not None:
            scores = np.maximum.reduceat(scores, starts)
        return top(scores, ids, tie)
    for text in list(qs.values())[:5]:
        search(encode(model, [text])[0])
    encoding, retrieval, total, vectors, ranks = [], [], [], [], {}
    for q, text in qs.items():
        start = clock()
        vec = encode(model, [text])[0]
        middle = clock()
        ranks[q] = search(vec)
        end = clock()
        encoding.append(middle-start)
        retrieval.append(end-middle)
        total.append(end-start)
        vectors.append(vec)
    vectors = np.stack(vectors)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    # Independent double-precision cosine over every query-window combination.
    reference = cosine_similarity(vectors.astype(float), matrix.astype(float))
    raw = np.stack([matrix @ vec for vec in vectors])
    error = float(abs(raw-reference).max())
    assert error < 1e-5
    if starts is not None:
        reference = np.column_stack([reference[:, i:j].max(axis=1)
                                   for i, j in zip(starts, [*starts[1:], len(matrix)])])
    checks = [top(row, ids, tie) for row in reference]
    return ranks, dict(bytes=matrix.nbytes, encode=stats(encoding), retrieval=stats(retrieval),
        total=stats(total), max_cosine_error=error,
        same_top10=sum(x[:10] == y[:10] for x,y in zip(checks, ranks.values())),
        same_top100_sets=sum(set(x) == set(y) for x,y in zip(checks, ranks.values())))


def main():
    docs, queries, splits = load(ARCHIVE)
    labels = splits["test"]
    qs = {q: queries[q] for q in sorted(labels)}
    meta = json.loads((CACHE/"meta.json").read_text())
    assert list(docs) == meta["ids"] and list(qs) == meta["queries"]
    times = meta["times"]
    ranks, costs = {}, {}
    ranks["A"], costs["A"] = timed_lex(docs, qs)
    assert evaluate(ranks["A"], labels) == {q: v["metrics"] for q,v in
                                            read("results/scifact_per_query.json").items()}
    lengths = dict(zip(docs, meta["lengths"]))
    qlengths = dict(zip(qs, meta["qlengths"]))
    matched = {d: text[:end] if lengths[d]>256 else text
               for (d,text),end in zip(docs.items(), meta["ends"])}
    ranks["C"], costs["C"] = timed_lex(matched, qs)
    model = load_model().eval()
    first, tails = [np.load(CACHE/(name+".npy")) for name in ("first","tails")]
    counts = np.array(meta["counts"])
    starts = counts.cumsum()-counts
    matrix = np.empty((counts.sum(),384), dtype=np.float32)
    matrix[starts] = first
    mask = np.ones(len(matrix), dtype=bool)
    mask[starts] = False
    matrix[mask] = tails
    for s, x, offsets in [("B",first,None), ("D",matrix,starts)]:
        ranks[s], costs[s] = timed_dense(model, x, list(docs), offsets, qs)
    rows = {s: {q: {k: r[k] for k in KEYS} for q,r in evaluate(ranks[s],labels).items()}
            for s in "ABCD"}
    per, groups, cases, comp = analyse(docs, qs, labels, lengths, qlengths, ranks, rows)
    save("benchmark_summary", dict(archive_sha256=SHA, split="test", metrics=KEYS,
        systems={s: macro(list(r.values())) for s,r in rows.items()}, groups=groups))
    save("per_query_metrics", per)
    save("case_studies", cases)
    save("complementarity", comp)
    save("paired_bootstrap", dict(seed=42, samples=10000, confidence=.95,
        comparisons={x+"-"+y: paired(rows,x,y) for x,y in ("BA","CA","BC","DB","DA","DC")}))
    save("token_analysis", dict(documents=len(docs), queries=len(qs), limit=256,
        width=WIDTH, overlap=OVERLAP, chunks=len(matrix), max_query=max(qlengths.values()),
        median=float(np.median(meta["lengths"])), long=sum(n>256 for n in lengths.values()),
        long_pairs=sum(lengths[d]>256 for row in labels.values() for d in row),
        any_long=groups["any_long"]["n"], histogram=dict(Counter(lengths.values())),
        chunk_counts=dict(Counter(meta["counts"]))))
    save("performance", dict(preparation=times, systems=costs,
                             validation_rss_bytes=psutil.Process().memory_info().rss))


if __name__ == "__main__":
    main()
