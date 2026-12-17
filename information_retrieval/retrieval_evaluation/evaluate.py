"""Run from this directory. The default checks the published files without rewriting."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import log1p
from pathlib import Path
import platform
import re
from statistics import median
import tempfile
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

if __package__:
    from .metrics import bootstrap, evaluate, macro, measure, ordered
else:
    from metrics import bootstrap, evaluate, macro, measure, ordered

ROOT = Path(__file__).resolve().parent
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SHA = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
PARAMS = dict(k1=1.2, b=0.75, depth=100, ties="ascending string ID",
              tokens="[a-z0-9]+ after lowercasing", threshold=1, gain="linear",
              denominator="all", unjudged=0, precision_denominator="k")


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def save(name, obj, write):
    path = ROOT / "results" / (name + ".json")
    if write:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(obj, indent=None if name.endswith("query") else 2,
                                   allow_nan=False) + "\n", encoding="utf8")
    elif read(path) != obj:
        raise ValueError(f"Results differ in {path.name}")


def belfast():
    data = read("data/belfast_judgements.json")
    cases = read("data/example_rankings.json")
    return {case["id"]: measure(case["ranking"], data["queries"][case["query"]]["grades"],
                                case["k"], **cases["options"]) for case in cases["cases"]}


def load(path):
    raw = path.read_bytes() if path.exists() else urlopen(URL, timeout=90).read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected SciFact archive hash")
    if not path.exists():
        path.write_bytes(raw)
    with ZipFile(path) as z:
        def records(file):
            return [json.loads(line) for line in z.read("scifact/"+file+".jsonl").splitlines()]
        docs = {r["_id"]: r["title"]+" "+r["text"] for r in records("corpus")}
        queries = {r["_id"]: r["text"] for r in records("queries")}
        splits = {}
        for split in ("train", "test"):
            labels = defaultdict(dict)
            for line in z.read(f"scifact/qrels/{split}.tsv").decode().splitlines()[1:]:
                q, d, g = line.split()
                if q not in queries or d not in docs or d in labels[q] or g != "1":
                    raise ValueError("Invalid judgement")
                labels[q][d] = int(g)
            splits[split] = dict(labels)
    return docs, queries, splits


def tokens(text):
    return re.findall("[a-z0-9]+", text.lower())


def retrieve(docs, queries, k1=1.2, b=0.75, depth=100):
    """Tutorial 01.01 with reusable postings, including zero-score tails."""
    index = defaultdict(list)
    lengths = {}
    for d, text in docs.items():
        counts = Counter(tokens(text))
        lengths[d] = sum(counts.values())
        for term, count in counts.items():
            index[term].append((d, count))
    n = len(docs)
    avg = sum(lengths.values()) / n or 1
    penalty = {d: k1*(1-b+b*l/avg) for d, l in lengths.items()}
    rankings = {}
    for q, text in queries.items():
        scores = dict.fromkeys(docs, 0.)
        for term in dict.fromkeys(tokens(text)):
            postings = index.get(term, [])
            df = len(postings)
            weight = log1p((n-df+0.5)/(df+0.5))
            for d, f in postings:
                scores[d] += weight*f*(k1+1)/(f+penalty[d])
        rankings[q] = ordered(scores)[:depth]
    return rankings


def run(path, write=False):
    docs, queries, splits = load(path)
    labels = splits["test"]
    start = perf_counter()
    rankings = retrieve(docs, {q: queries[q] for q in labels},
                        **{k: PARAMS[k] for k in ("k1", "b", "depth")})
    elapsed = perf_counter()-start
    rows = evaluate(rankings, labels)
    report = dict(url=URL, sha256=SHA, split="test", parameters=PARAMS,
                  documents=len(docs), queries=len(queries),
                  splits={s: [len(t), sum(map(len, t.values()))] for s, t in splits.items()},
                  positives=dict(Counter(str(len(v)) for v in labels.values())),
                  means=macro(list(rows.values())),
                  medians={key: median(r[key] for r in rows.values()) for key in rows["1"]})
    per_query = {q: dict(metrics=row, relevant=len(labels[q]),
                         hits={d: i for i, d in enumerate(rankings[q], 1) if d in labels[q]})
                 for q, row in rows.items()}
    save("scifact_per_query", per_query, write)
    save("scifact_metrics", report, write)
    save("bootstrap_intervals", dict(seed=42, samples=10000, confidence=.95,
                                    method="query percentile", intervals=bootstrap(rows)), write)
    save("belfast_metrics", belfast(), write)
    print(platform.platform(), platform.processor(), platform.python_version(), np.__version__)
    print(f"Index and retrieval: {elapsed:.6f} seconds")
    print(report["means"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", type=Path, default=Path(tempfile.gettempdir())/"scifact03.zip")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    run(args.archive, args.write)
