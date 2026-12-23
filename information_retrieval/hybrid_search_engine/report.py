"""Reconstruct rankings, audit history and summarise the measured calls."""

from pathlib import Path
import gzip
import hashlib
import json
from collections import defaultdict
from ..scifact.catalogue import dump, read, verified, SOURCE
from ..retrieval_evaluation.metrics import measure, macro, bootstrap
from ..cross_encoder_reranking.evaluate import rerank
from ..hybrid_search.rrf import fuse

ROOT = Path(__file__).parent
OUT = ROOT / "results"


def rankings(row):
    h = row["h"]
    assert h == [d for d, _, _ in fuse([row["a"], row["b"]])]
    ranks = dict(bm25=row["a"], dense=row["b"], hybrid=h)
    for k, scores in row["scores"].items():
        assert len(scores) == int(k)
        ranks[k] = rerank(h, scores + [0.0] * (100 - int(k)), int(k))
    return ranks


def metrics(row, rel):
    m = measure(row, rel, 10)
    return dict(
        ndcg10=m["ndcg"],
        mrr10=m["rr"],
        hit5=measure(row, rel, 5)["hit"],
        recall100=measure(row, rel, 100)["recall"],
    )


def main():
    papers, claims, old = verified()
    historical = json.loads(
        gzip.decompress((SOURCE / "research/candidates.json.gz").read_bytes())
    )
    logits = read(ROOT.parent / "cross_encoder_reranking/results/logits.json")
    perf = read(OUT / "performance.json")["ms"]
    rows = {
        q: v
        for file in sorted(OUT.glob("queries_*.json"))
        for q, v in read(file).items()
    }
    assert rows.keys() == claims.keys()
    values = {k: {} for k in perf}
    changes = defaultdict(dict)
    cases = defaultdict(list)
    coverage = {}
    for q, row in rows.items():
        rel = dict.fromkeys(claims[q]["relevant"], 1)
        ranks = rankings(row)
        for k, order in ranks.items():
            assert len(set(order)) == 100 and set(order) <= papers.keys()
            values[k][q] = metrics(order, rel)
            if k in ("bm25", "dense"):
                ref = historical[q]["A" if k == "bm25" else "B"][:100]
            else:
                ref = old[q] if k == "hybrid" else rerank(old[q], logits[q], int(k))
            if order != ref:
                changes[k][q] = [
                    i for i, (x, y) in enumerate(zip(order, ref), 1) if x != y
                ]
        for n in (5, 10, 20, 50, 100):
            coverage[n] = coverage.get(n, 0) + int(bool(set(row["h"][:n]) & rel.keys()))
        base = values["hybrid"][q]
        new = values["100"][q]
        delta = new["ndcg10"] - base["ndcg10"]
        cases["tie" if abs(delta) < 1e-12 else "win" if delta > 0 else "loss"].append(q)
        if new["hit5"] != base["hit5"]:
            cases["rescue" if new["hit5"] else "drop"].append(q)
    summary = {k: macro(list(v.values())) for k, v in values.items()}
    ci = {k: bootstrap(v, values["hybrid"]) for k, v in values.items() if k != "hybrid"}
    dump(
        OUT / "summary.json",
        dict(
            metrics=summary,
            coverage=coverage,
            ci_vs_hybrid=ci,
            changed_positions=changes,
        ),
    )
    dump(OUT / "cases.json", cases)
    decisions = {}
    for j, name in enumerate(("median", "p95")):
        latency = {k: v["total"][j] for k, v in perf.items()}
        for metric in ("ndcg10", "hit5"):
            best = -1
            frontier = []
            for k in sorted(values, key=latency.get):
                if summary[k][metric] > best:
                    frontier.append(k)
                    best = summary[k][metric]
            budgets = {
                b: next((k for k in reversed(frontier) if latency[k] <= b), None)
                for b in [25, 50, 100, 200, 500]
            }
            decisions[name + "_" + metric] = dict(frontier=frontier, budgets=budgets)
    dump(OUT / "pareto.json", decisions)
    dump(
        OUT / "checksums.json",
        {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(OUT.glob("*.json"))
            if p.name != "checksums.json"
        },
    )
    print(
        summary,
        coverage,
        {k: len(v) for k, v in cases.items()},
        {k: len(v) for k, v in changes.items()},
    )


if __name__ == "__main__":
    main()
