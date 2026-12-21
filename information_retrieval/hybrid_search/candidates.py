"""Reconstruct both depth-500 lists. Refuse drift before performing any fusion."""
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from ..retrieval_benchmark.encode_corpus import ARCHIVE, load, load_model, encode
from ..retrieval_evaluation.evaluate import retrieve, evaluate

ROOT = Path(__file__).resolve().parent


def main():
    docs, queries, splits = load(ARCHIVE)
    labels = splits["test"]
    qs = {q: queries[q] for q in sorted(labels)}
    assert (len(docs), len(qs), sum(map(len, labels.values()))) == (5183, 300, 339)
    previous = ROOT.parent / "retrieval_benchmark/results"
    old = json.loads((previous/"per_query_metrics.json").read_text())
    keys = json.loads((previous/"benchmark_summary.json").read_text())["metrics"]
    assert old.keys() == qs.keys()
    start = perf_counter()
    a = retrieve(docs, qs, depth=500)
    model = load_model()
    ids = sorted(docs)
    matrix = model.encode([docs[d] for d in ids], batch_size=16, normalize_embeddings=True,
                          show_progress_bar=False)
    np.testing.assert_allclose(np.linalg.norm(matrix,axis=1), 1, atol=1e-6)
    b = {}
    for q, text in qs.items():
        scores = matrix @ encode(model, [text])[0]
        b[q] = [ids[i] for i in np.argsort(-scores,kind="stable")[:500]]
    for name, runs in [("A",a), ("B",b)]:
        for q, row in evaluate(runs, labels).items():
            assert len(set(runs[q])) == 500
            assert {d:i for i,d in enumerate(runs[q][:100],1) if d in labels[q]} == old[q]["hits"][name], q
            np.testing.assert_allclose([row[k] for k in keys], old[q]["metrics"][name], atol=1e-12, rtol=0)
    print("Baseline checks passed", perf_counter()-start, flush=True)
    out = ROOT/"research"
    out.mkdir(exist_ok=True)
    payload = {q: dict(A=a[q], B=b[q], relevant=list(labels[q])) for q in qs}
    (out/"candidates.json.gz").write_bytes(gzip.compress(
        json.dumps(payload,separators=(",",":")).encode(),mtime=0))


if __name__ == "__main__":
    main()
