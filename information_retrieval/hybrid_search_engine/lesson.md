# How do you build a hybrid search engine from scratch?

**01.07 · Information Retrieval capstone** | [Previous experiment](https://www.mingzetang.dev/lab/information-retrieval/cross-encoder-reranking) | [Source](https://github.com/tangmz/ai_lab/tree/main/information_retrieval/hybrid_search_engine)

> Ribosomopathies have a low degree of cell and tissue specific pathology.

SciFact links that claim to *Ribosome-Mediated Specificity in Hox mRNA Translation and Vertebrate Tissue Patterning*. Imagine a researcher will read five papers. Would you spend 100 ms scoring the first twenty candidates? Predict whether the paper can reach the reader.

We need a service that accepts new text, an offline job that prepares papers, and a separate evaluator that knows the answers. The default path below runs a CPU demonstration and replays measured rankings. To run fresh inference too, use the optional index cell.

~~~python
import sys, subprocess, json, os, tempfile
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = next(
    (
        p
        for p in [Path.cwd(), *Path.cwd().parents]
        if (p / "information_retrieval/scifact").exists()
    ),
    None,
)
if root is None:
    root = Path("ai_lab").resolve()
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/tangmz/ai_lab.git",
            str(root),
        ],
        check=True,
    )
sys.path.insert(0, str(root))
module = root / "information_retrieval"
folder = module / "hybrid_search_engine/results"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


catalogue = module / "scifact/v1"
titles, claims = [read(catalogue / f"{name}.json") for name in ("titles", "claims")]
case = read(module / "cross_encoder_reranking/results/cases.json")["rescue"]
q = case["query"]
paper = next(
    p["id"] for p in case["papers"] if p["judged"] and (p["after"] or 101) <= 5
)
print(len(titles), "papers,", len(claims), "claims")
print(claims[q]["claim"], titles[paper], sep="\n")
~~~

## Prepare once, search repeatedly

A paper has a permanent string key. Its rank changes with the query. The benchmark uses title, a space and abstract. For a quick experiment index just the titles. A posting stores the paper key and term frequency. Saving document lengths lets us penalise long titles without reading them again.

For $N$ titles and $n$ containing the term, its weight is $\log(1+(N-n+0.5)/(n+0.5))$. A term occurring twice in an average-length title gets a multiplier $2(2.2)/(2+1.2)=1.375$. The third occurrence buys less than the second.

~~~python
from collections import Counter, defaultdict
from math import log1p
from information_retrieval.retrieval_evaluation.evaluate import tokens

postings, lengths = defaultdict(list), {}
for d, title in titles.items():
    counts = Counter(tokens(title))
    lengths[d] = sum(counts.values())
    for term, f in counts.items():
        postings[term].append((d, f))
scratch = tempfile.TemporaryDirectory()
path = Path(scratch.name) / "titles.json"
path.write_text(json.dumps([postings, lengths]), encoding="utf8")
postings, lengths = read(path)
query = "How does sleep deprivation affect memory?"
average = np.mean(list(lengths.values()))
scores = Counter()
for term in dict.fromkeys(tokens(query)):
    matches = postings.get(term, [])
    weight = log1p((len(titles) - len(matches) + 0.5) / (len(matches) + 0.5))
    for d, f in matches:
        penalty = 1.2 * (0.25 + 0.75 * lengths[d] / average)
        scores[d] += weight * f * 2.2 / (f + penalty)
for d in sorted(scores, key=lambda d: (-scores[d], d))[:3]:
    print(round(scores[d], 3), titles[d])
~~~

## Store the second representation

A dense index stores a row per paper in exactly the same order as the paper file. Changing that order silently assigns scores to the wrong titles. The engine checks file hashes and the index version on load. MiniLM sees at most 256 tokens including special tokens. We average the visible token states, excluding padding, then divide by the L2 norm. For unit rows $D$ and a unit query $u$, all cosine scores are $Du$. With 5,183 rows exact search is practical.

Set LIVE to True after installing the dependencies in the README. In Colab the optional cell uses the runtime PyTorch build. With INDEX07 set to an existing index we can skip rebuilding. The second model loads only when requested.

~~~python
LIVE = bool(os.getenv("INDEX07"))
if LIVE:
    if "google.colab" in sys.modules:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "sentence-transformers",
                "psutil",
            ],
            check=True,
        )
    from information_retrieval.hybrid_search_engine import SearchEngine

    index = Path(os.getenv("INDEX07", "indexes/scifact"))
    if not (index / "manifest.json").exists():
        print(SearchEngine.build(index))
    engine = SearchEngine.load(index)
    vector = engine.infer([query])[0]
    print(engine.matrix.shape, np.linalg.norm(vector))
    for r in engine.search(query, rerank=True, rerank_depth=10):
        print(r.rank, r.original, r.title)
else:
    print("FP32 vector payload in bytes", len(titles) * 384 * 4)
~~~

## Which papers survive fusion?

Each source contributes $1/(60+r)$ for a one-based position $r$ within its first 100. A missing paper contributes zero. Two second places give $2/62=0.032258$, exceeding a lone first place at $1/61=0.016393$. The union can contain 200 papers. Trimming it to 100 creates another opportunity to lose evidence.

~~~python
from information_retrieval.hybrid_search.rrf import fuse

rows = {
    key: r
    for file in sorted(folder.glob("queries_*.json"))
    for key, r in read(file).items()
}
row = rows[q]


def rank(ids, d):
    return ids.index(d) + 1 if d in ids else None


fused = fuse([row["a"], row["b"]])
assert [d for d, _, _ in fused] == row["h"]
print(titles[paper])
print("BM25, dense, fused", *[rank(row[k], paper) for k in "abh"])
print("Score and contributions", next(x[1:] for x in fused if x[0] == paper))
~~~

## A different question for the second model

A cross-encoder jointly reads a claim and one candidate. A logit orders candidates within the prefix. It is neither a calibrated probability nor comparable to an RRF score. Sort only the scored papers, preserve ties and append the untouched suffix. Even a perfect prefix sort cannot promote the paper in position 39 if the prefix ends at 20.

~~~python
def replay(r, k):
    if k in ("bm25", "dense", "hybrid"):
        return r[{"bm25": "a", "dense": "b", "hybrid": "h"}[k]]
    n = int(k)
    return [r["h"][i] for i in sorted(range(n), key=lambda i: -r["scores"][k][i])] + r[
        "h"
    ][n:]


for k in row["scores"]:
    pos = rank(row["h"], paper)
    print(
        k,
        "candidates → rank",
        rank(replay(row, k), paper),
        "logit",
        row["scores"][k][pos - 1] if pos <= int(k) else "unscored",
    )
~~~

## Evaluate the whole list

Judgements identify evidence that may support or challenge the claim. Unjudged papers receive zero credit and their usefulness remains unknown. A single judged paper at rank four earns $1/\log_2(5)=0.43068$ NDCG at ten. With several judged papers divide by the ideal discounted gain. Hit at five only asks whether one appears. Recall at 100 cannot change through a permutation of those 100.

~~~python
from information_retrieval.retrieval_evaluation.metrics import measure

summary = read(folder / "summary.json")
perf = read(folder / "performance.json")
methods = list(summary["metrics"])
quality = {}
for k in methods:
    ndcg = [
        measure(replay(r, k), dict.fromkeys(claims[i]["relevant"], 1), 10)["ndcg"]
        for i, r in rows.items()
    ]
    quality[k] = np.mean(ndcg)
    assert abs(quality[k] - summary["metrics"][k]["ndcg10"]) < 1e-12
    print(k, round(quality[k], 5), round(300 * summary["metrics"][k]["hit5"]), "hits")
print(
    "Paired interval, depth 100 minus fusion", summary["ci_vs_hybrid"]["100"]["ndcg10"]
)
~~~

## Measure what a caller waits for

Time the entire serial search call after warm-up, including assembly. Component percentiles can occur on different calls. Summing them would invent a request. Here each sample includes live inference whenever required. Inspect the raw observations before deciding whether a latency target is credible.

~~~python
fig, ax = plt.subplots(figsize=(8, 3.7))
for i, k in enumerate(methods):
    times = [s[k]["total"] for _, s in perf["samples"]]
    median, tail = np.percentile(times, [50, 95])
    print(k, round(median, 2), round(tail, 2), "ms")
    ax.plot([median, tail], [i, i], color="#235d77", marker="o")
ax.set(
    yticks=range(len(methods)),
    yticklabels=methods,
    xlabel="Warm search time (ms, logarithmic scale)",
    xscale="log",
    title="Median to 95th percentile across 60 calls per method",
)
ax.spines[["right", "top"]].set_visible(False)
plt.tight_layout()
plt.show()
~~~

## Choose a service target

Change the budget and the objective below. A configuration is dominated if another is at least as good on both dimensions and better on one. A frontier is specific to the chosen metric, hardware and workload. Reusing these claims to choose a system makes the decision exploratory. Paired intervals describe sampling variation across claims, excluding hardware drift and any correction for comparing several alternatives.

~~~python
budget, objective = 100, "ndcg10"
fig, ax = plt.subplots(figsize=(8, 4))
for k in methods:
    x, y = perf["ms"][k]["total"][1], summary["metrics"][k][objective]
    ax.scatter(x, y, color="#135e59")
    ax.annotate(k, (x, y), xytext=(4, 5), textcoords="offset points")
ax.axvline(budget, ls="--", color="#9b4b18")
ax.set(
    xscale="log",
    xlabel="P95 milliseconds",
    ylabel=objective,
    title="Which methods fit to the left of the budget?",
)
ax.margins(0.14)
plt.tight_layout()
plt.show()
for j, name in enumerate(["median", "P95"]):
    eligible = [k for k in methods if perf["ms"][k]["total"][j] <= budget]
    print(
        name,
        max(eligible, key=lambda k: summary["metrics"][k][objective], default="none"),
    )
~~~

## Find the point at which evidence disappeared

Inspect a miss. A source rank beyond 100 means no contribution. A union rank beyond 100 means fusion discarded a candidate that had survived at least one source. A zero BM25 score reflects only the ID tie rule. Expanding both sources changes their contributions, so the full-corpus experiment is a separate ranking.

~~~python
failures = read(folder / "failures.json")
print(len(failures), "claims without a judged candidate")
for item in list(failures.values())[:2]:
    print(item["claim"])
    for p in item["papers"].values():
        print(p["title"], "BM25", p["bm25"], "dense", p["dense"], "union", p["union"])
~~~

## Exercises and worked decisions

1. Set the budget to 25 ms and the objective to hit5. What survives? Compare with the saved frontier. Try 1 ms too. An empty feasible set means the target needs revisiting.
2. Increase the returned list from five to ten. Does it rescue a paper missing from all 100? No. Change candidate generation before spending more on reranking.
3. Run the CLI on your own claim, start the local API as described in the README and open /docs. Compare the returned IDs and original ranks. A discrepancy warrants checking the manifest and options before comparing latency. HTTP serialisation adds work outside these measurements.

~~~python
print(read(folder / "pareto.json")["p95_hit5"])
print(
    'Try locally: python -m information_retrieval.hybrid_search_engine search indexes/scifact "'
    + query
    + '"'
)
~~~

The small differences between the leading systems warrant testing with fresh claims and realistic concurrent traffic. Start with ordinary RRF for a tight latency target. Before accepting the extra model, specify which ranking failures justify its cost.
