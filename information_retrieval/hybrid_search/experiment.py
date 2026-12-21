"""Reproduce the 01.05 comparisons from verified, complete candidate lists."""
from collections import Counter
import gzip
import json
import platform
from statistics import fmean
from importlib.metadata import version

import numpy as np

from .candidates import ROOT, ARCHIVE, load
from .rrf import fuse
from ..retrieval_benchmark.analysis import KEYS
from ..retrieval_evaluation.evaluate import SHA, tokens
from ..retrieval_evaluation.metrics import evaluate, measure, macro, bootstrap

K = [1, 5, 10, 20, 30, 60, 100, 200]
DEPTH = [10, 20, 50, 100, 200, 500]
TARGET = "ndcg@10"
EPS = 1e-12
OUT = ROOT / "results"


def save(name, value):
    OUT.mkdir(exist_ok=True)
    (OUT/(name+".json")).write_text(json.dumps(value, allow_nan=False, ensure_ascii=False,
        separators=(",", ":"))+"\n", encoding="utf8")


def rows(lists, labels):
    return {q: {k: row[k] for k in KEYS} for q, row in evaluate(lists, labels).items()}


def sign(x):
    return "win" if x > EPS else "loss" if x < -EPS else "tie"


def paired(c, base):
    diffs = {q: {k: c[q][k]-base[q][k] for k in KEYS} for q in sorted(c)}
    intervals = bootstrap(c, base, seed=42, samples=10000)
    arr = np.array([row[TARGET] for row in diffs.values()])
    ix = np.random.default_rng(42).integers(len(arr), size=(10000,len(arr)))
    means = arr[ix].mean(axis=1)
    np.testing.assert_allclose(np.quantile(means,[.025,.975]), intervals[TARGET], atol=1e-12)
    return dict(delta=macro(list(diffs.values())), intervals=intervals,
                adjusted=np.quantile(means,[.0125,.9875]).tolist(),
                counts={k:dict(Counter(sign(r[k]) for r in diffs.values())) for k in KEYS})


def describe(doc, orders):
    a,b,c = [o.index(doc)+1 if doc in o else None for o in orders]
    parts = [1/(60+r) if r and r <= 100 else 0. for r in (a,b)]
    return dict(id=doc, ranks=[a,b,c], parts=parts, score=sum(parts))


def main():
    candidates = json.loads(gzip.decompress((ROOT/"research/candidates.json.gz").read_bytes()))
    docs, claims, splits = load(ARCHIVE)
    labels = splits["test"]
    ids = sorted(labels)
    assert set(ids) == candidates.keys()
    inputs = {q: [candidates[q][s] for s in "AB"] for q in ids}
    previous = ROOT.parent/"retrieval_benchmark/results/per_query_metrics.json"
    old = json.loads(previous.read_text())
    runs = {s:{q:inputs[q][j] for q in ids} for j,s in enumerate("AB")}
    values = {s:rows(runs[s],labels) for s in "AB"}
    for q in ids:
        assert set(candidates[q]["relevant"]) == labels[q].keys()
        for s in "AB":
            assert len(runs[s][q]) == len(set(runs[s][q])) == 500
            np.testing.assert_allclose(list(values[s][q].values()), old[q]["metrics"][s],
                                       atol=1e-12, rtol=0)
    def combine(k=60, depth=100, weights=None):
        return {q:[d for d,_,_ in fuse(inputs[q],k=k,depth=depth,weights=weights)] for q in ids}
    runs["C"] = combine()
    values["C"] = rows(runs["C"],labels)
    aggregates = {s:macro(list(v.values())) for s,v in values.items()}
    save("summary", dict(systems=aggregates, metrics=KEYS, archive=SHA, model="sentence-transformers/all-MiniLM-L6-v2",
         revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41", split="test", n=len(ids),
         k=60,depth=100,limit=100, primary=TARGET, tolerance=EPS, python=platform.python_version(),
         os=platform.platform(),cpu=platform.processor(), versions={n:version(n) for n in
         ["torch","numpy","sentence-transformers","transformers","matplotlib","nbclient"]}))
    save("paired",dict(seed=42,samples=10000,comparisons={s:paired(values["C"],values[s]) for s in "AB"}))
    grid = {}
    coverage = {}
    for depth in DEPTH:
        grid[depth] = {}
        for k in K:
            fused = combine(k,depth)
            grid[depth][k] = macro(list(rows(fused,labels).values()))
            if k != 60:
                continue
            totals = Counter()
            records = []
            for q in ids:
                a,b = [set(x[:depth]) for x in inputs[q]]
                union = a|b
                rel = labels[q].keys()
                ideal = sorted(union & rel)
                totals["available"] += len(ideal)
                totals["absent"] += len(rel-union)
                info = dict(size=len(union), shared=len(a&b), jaccard=len(a&b)/len(union),
                            recall=len(ideal)/len(rel), oracle=measure(ideal,labels[q],10)["ndcg"])
                for cutoff in (10,100):
                    hits = set(fused[q][:cutoff]) & rel
                    totals[f"kept{cutoff}"] += len(hits)
                    totals[f"left_out{cutoff}"] += len(ideal)-len(hits)
                    for s in "AB":
                        baseline = set(runs[s][q][:cutoff]) & rel
                        totals[f"gained_vs_{s}_{cutoff}"] += len(hits-baseline)
                        totals[f"lost_vs_{s}_{cutoff}"] += len(baseline-hits)
                records.append(info)
            coverage[depth] = dict(pairs=dict(totals), means=macro(records))
    save("grid",grid)
    save("coverage",coverage)
    weights = {}
    for i in range(11):
        fused = combine(weights=[i/10,(10-i)/10])
        weights[str(i/10)] = macro(list(rows(fused,labels).values()))
        if i in (0,10):
            assert all(fused[q]==inputs[q][int(i==0)][:100] for q in ids)
    save("weights",weights)
    per, explorer, buckets, examples = {}, {}, {}, {}
    for q in ids:
        orders = [runs[s][q] for s in "ABC"]
        scores = [values[s][q][TARGET] for s in "ABC"]
        a,b,c = [bool(v) for v in scores]
        outcome = ("both" if b else "A_only") if a else ("B_only" if b else "neither")
        assert outcome == old[q]["outcome"]
        terms = set(tokens(claims[q]))
        overlap = max(len(terms & set(tokens(docs[d])))/len(terms) for d in labels[q])
        assert abs(overlap-old[q]["overlap"]) < EPS
        changes = {s:[values["C"][q][k]-values[s][q][k] for k in KEYS] for s in "AB"}
        per[q] = dict(outcome=outcome, overlap=overlap, delta=changes,
                      metrics={s:[values[s][q][k] for k in KEYS] for s in "ABC"})
        for key in [outcome,"low" if overlap<.5 else "higher"]:
            buckets.setdefault(key,[]).append(q)
        relevant = [describe(d,orders) for d in sorted(labels[q])]
        explorer[q] = dict(claim=claims[q], relevant=relevant, A=orders[0][:100], B=orders[1][:100])
        first = orders[2][0]
        leader = describe(first,orders)
        flags = dict(improves=scores[2]>max(scores[:2])+EPS, rescues_A=not a and c,
                     rescues_B=not b and c, demotes_first=any(o[0] in labels[q] for o in orders[:2])
                     and first not in labels[q], neither=not a and not b,
                     agreement=all(leader["parts"]) and first not in (orders[0][0],orders[1][0]))
        for key,yes in flags.items():
            if yes and key not in examples:
                examples[key]=dict(query=q, claim=claims[q], relevant=relevant, leader=leader,
                                   ndcg=scores,delta=changes)
    groups = {key:dict(n=len(group), hits={s:sum(values[s][q]["hit@10"] for q in group) for s in "ABC"},
                ndcg={s:fmean(values[s][q][TARGET] for q in group) for s in "ABC"})
              for key,group in buckets.items()}
    assert [groups[g]["n"] for g in ("A_only","B_only","both","neither")] == [27,23,215,35]
    save("groups",groups)
    save("cases",examples)
    save("per_query",per)
    for i in range(0,len(ids),25):
        save(f"explorer_{i//25:02}",{q:explorer[q] for q in ids[i:i+25]})
    save("index",{q:f"explorer_{i//25:02}.json" for i,q in enumerate(ids)})
    print("RESULT", json.dumps(dict(aggregates=aggregates,groups=groups,coverage=coverage[100])))
    print("GRID", {d:[round(v[TARGET],6) for v in row.values()] for d,row in grid.items()})
    print("WEIGHTS",[round(v[TARGET],6) for v in weights.values()])


if __name__ == "__main__":
    main()
