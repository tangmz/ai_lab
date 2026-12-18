"""Prepare temporary vectors for the benchmark. Run from the repository root."""
from pathlib import Path
from time import perf_counter as clock
import tempfile
import json
import platform

import numpy as np
import psutil
import torch
from ..semantic_search.semantic_search import load_model, encode, MODEL, REVISION
from ..retrieval_evaluation.evaluate import load, read, retrieve, evaluate

CACHE = Path(tempfile.gettempdir()) / "lab04"
ARCHIVE = CACHE.parent / "scifact03.zip"
WIDTH, OVERLAP, BATCH = 254, 48, 16


def windows(ids):
    for start in range(0, len(ids), WIDTH - OVERLAP):
        yield ids[start:start+WIDTH]
        if start + WIDTH >= len(ids):
            break


@torch.inference_mode()
def embed(model, chunks):
    tok = model.tokenizer
    output = np.empty((len(chunks), 384), dtype=np.float32)
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
    for start in range(0, len(order), BATCH):
        indices = order[start:start+BATCH]
        batch = [[tok.cls_token_id, *chunks[i], tok.sep_token_id] for i in indices]
        width = max(map(len, batch))
        x = torch.tensor([row + [tok.pad_token_id]*(width-len(row)) for row in batch])
        mask = (x != tok.pad_token_id).long()
        states = model[0]({"input_ids": x, "attention_mask": mask})["token_embeddings"]
        pooled = (states*mask.unsqueeze(-1)).sum(1)/mask.sum(1, keepdim=True)
        output[indices] = torch.nn.functional.normalize(pooled).numpy()
        if start % 800 == 0:
            print(start, len(order), flush=True)
    np.testing.assert_allclose(np.linalg.norm(output, axis=1), 1, atol=1e-6)
    return output


def main():
    CACHE.mkdir(exist_ok=True)
    docs, queries, splits = load(ARCHIVE)
    labels = splits["test"]
    qs = {q: queries[q] for q in sorted(labels)}
    baseline = evaluate(retrieve(docs, qs), labels)
    assert baseline == {q: r["metrics"] for q, r in read("results/scifact_per_query.json").items()}
    times = dict(cpu=platform.processor(), os=platform.platform(), python=platform.python_version(),
                 torch=torch.__version__, threads=torch.get_num_threads(), batch=BATCH,
                 model=MODEL, revision=REVISION, numpy=np.__version__)
    start = clock()
    model = load_model().eval()
    times["cached_load_s"] = clock()-start
    tok = model.tokenizer
    assert model.max_seq_length == WIDTH+2 and tok.num_special_tokens_to_add() == 2
    tok.backend_tokenizer.no_truncation()
    tok.backend_tokenizer.no_padding()
    start = clock()
    pieces = tok(list(docs.values()), truncation=False, padding=False,
                 add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    groups = [list(windows(row)) for row in pieces["input_ids"]]
    ends = [offsets[min(WIDTH, len(offsets))-1][1] for offsets in pieces["offset_mapping"]]
    lengths = [len(row)+2 for row in pieces["input_ids"]]
    assert max(lengths) > 256
    times["tokenise_split_s"] = clock()-start
    qlengths = [len(row) for row in tok(list(qs.values()), truncation=False)["input_ids"]]
    print("Median, over, max query:", np.median(lengths), sum(n>256 for n in lengths), max(qlengths))
    start = clock()
    encode(model, [next(iter(qs.values()))])
    times["first_query_s"] = clock()-start
    for name, chunks in [("first", [g[0] for g in groups]),
                         ("tails", [x for g in groups for x in g[1:]])]:
        start = clock()
        vectors = embed(model, chunks)
        times[name+"_s"] = clock()-start
        np.save(CACHE/(name+".npy"), vectors)
        if name == "first":
            sample = np.arange(0, len(docs), 200)
            ref = encode(model, [list(docs.values())[i] for i in sample])
            times["encoder_max_error"] = float(abs(ref-vectors[sample]).max())
            assert times["encoder_max_error"] < 1e-5
        print(times, flush=True)
    times["rss_bytes"] = psutil.Process().memory_info().rss
    (CACHE/"meta.json").write_text(json.dumps(dict(times=times, ends=ends, lengths=lengths,
        counts=list(map(len, groups)), qlengths=qlengths, ids=list(docs), queries=list(qs))))


if __name__ == "__main__":
    main()
