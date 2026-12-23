"""Serial core latency and separate effectiveness pass. Run as a module."""

import os
import platform
import sys
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import psutil
import torch
import transformers
from . import SearchEngine, dump, read, tokens, ordered, fuse

ROOT = Path(__file__).parent
OUT = ROOT / "results"
CONFIG = {"bm25": 0, "dense": 0, "hybrid": 0, **{str(n): n for n in (10, 20, 50, 100)}}


def run(path):
    torch.manual_seed(42)
    start = clock()
    engine = SearchEngine.load(path)
    load = clock() - start
    claims = read(ROOT.parent / "scifact/v1/claims.json")
    ids = sorted(claims)
    sample = np.random.default_rng(42).choice(ids, 30, replace=False).tolist()

    def call(q, key):
        n = CONFIG[key]
        times = {}
        start = clock()
        rows = engine.search(
            claims[q]["claim"],
            method="hybrid" if n else key,
            rerank=bool(n),
            rerank_depth=n or None,
            top_k=100,
            trace=times,
        )
        times["total"] = (clock() - start) * 1000
        return rows, times

    first = {k: call(ids[0], k)[1] for k in CONFIG}
    for q in ids[1:4]:
        for k in CONFIG:
            call(q, k)
    samples = []
    keys = list(CONFIG)
    for i, q in enumerate(sample * 2):
        j = i % len(keys)
        samples.append([q, {k: call(q, k)[1] for k in keys[j:] + keys[:j]}])
    stats = {
        k: {
            stage: np.percentile([r[k][stage] for _, r in samples], [50, 95]).tolist()
            for stage in first[k]
        }
        for k in keys
    }
    dump(
        OUT / "performance.json",
        dict(
            samples=samples,
            ms=stats,
            first_ms=first,
            index_load_s=load,
            models=engine.cost,
            cpu=platform.processor(),
            os=platform.platform(),
            threads=torch.get_num_threads(),
            device=engine.device,
            gpu=torch.cuda.get_device_name() if engine.device == "cuda" else None,
            rss=psutil.Process().memory_info().rss,
            peak_allocated=torch.cuda.max_memory_allocated()
            if engine.device == "cuda"
            else None,
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            transformers=transformers.__version__,
            blas_threads=os.getenv("OPENBLAS_NUM_THREADS"),
        ),
    )
    print("timed", flush=True)
    shard = {}
    misses = {}
    for i, q in enumerate(ids, 1):
        rows = {k: call(q, k)[0] for k in keys}
        a, b, h = [[r.id for r in rows[k]] for k in keys[:3]]
        scores = {}
        for k in keys[3:]:
            n = int(k)
            prefix = sorted(rows[k][:n], key=lambda r: r.original)
            scores[k] = [r.logit for r in prefix]
            assert [r.id for r in rows[k]] == sorted(
                h[:n], key=dict(zip(h, scores[k])).get, reverse=True
            ) + h[n:]
        shard[q] = dict(a=a, b=b, h=h, scores=scores)
        rel = claims[q]["relevant"]
        if not set(h).intersection(rel):
            text = claims[q]["claim"]
            raw = engine.lexical(dict.fromkeys(tokens(text)))
            left = ordered(raw)
            right = ordered(
                dict(zip(engine.ids, engine.matrix @ engine.infer([text])[0]))
            )
            deeper = [
                d for d, _, _ in fuse([left, right], depth=len(left), limit=len(left))
            ]
            union = [d for d, _, _ in fuse([a, b], limit=200)]
            misses[q] = dict(
                claim=text,
                papers={
                    d: dict(
                        title=engine.papers[d][0],
                        bm25=left.index(d) + 1,
                        score=raw[d],
                        dense=right.index(d) + 1,
                        union=union.index(d) + 1 if d in union else None,
                        full_rrf=deeper.index(d) + 1,
                    )
                    for d in rel
                },
            )
        if i % 25 == 0:
            dump(OUT / f"queries_{i // 25 - 1:02}.json", shard)
            shard = {}
            print(i, flush=True)
    dump(OUT / "failures.json", misses)


if __name__ == "__main__":
    run(sys.argv[1])
