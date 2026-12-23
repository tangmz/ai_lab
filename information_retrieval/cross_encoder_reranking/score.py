"""Score every fixed candidate once. Keep the model cache outside Git."""
import os
import platform
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..scifact.catalogue import DEPTHS, verified, dump

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REV = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
BATCH = 16
OUT = Path(__file__).parent/"results"


def main():
    papers, claims, ranks = verified()
    docs = {d:p["title"]+" "+p["abstract"] for d,p in papers.items()}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    start = clock()
    source = os.getenv("LOCAL_CE", MODEL)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REV)
    model = AutoModelForSequenceClassification.from_pretrained(source,revision=REV).eval().to(device)
    assert model.config.max_position_embeddings == 512 and model.config.num_labels == 1
    load_s = clock()-start
    print(device,model.config.num_hidden_layers,load_s,flush=True)

    @torch.inference_mode()
    def score(q, n, batch=BATCH):
        results = []
        for i in range(0,n,batch):
            texts = [docs[d] for d in ranks[q][i:min(i+batch,n)]]
            x = tokenizer([claims[q]["claim"]]*len(texts), texts, padding=True,
                          truncation="only_second", max_length=512,return_tensors="pt")
            results.extend(model(**x.to(device)).logits[:,0].cpu().tolist())
        return results

    def timed(q,n):
        start = clock()
        logits = score(q,n)
        sorted(range(n),key=lambda i:-logits[i])
        return logits,(clock()-start)*1000

    ids = sorted(claims)
    first = timed(ids[0], 100)[1]
    for q in ids[1:4]:
        timed(q,100)
    scores = {}
    start = clock()
    for i,q in enumerate(ids):
        scores[q] = score(q,100)
        if i%25 == 0:
            print(i,clock()-start,flush=True)
    seconds = clock()-start
    dump(OUT/"logits.json",scores)
    sample = np.random.default_rng(42).choice(ids,30,replace=False).tolist()
    times = {q:{} for q in sample}
    for i,q in enumerate(sample):
        for n in DEPTHS[i%5:]+DEPTHS[:i%5]:
            _, times[q][n] = timed(q,n)
    error = max(abs(score(q,1,1)[0]-scores[q][0]) for q in sample)
    assert error < .001, error
    dump(OUT/"performance.json",dict(model=MODEL,revision=REV,device=device,
         hardware=torch.cuda.get_device_name() if device=="cuda" else platform.processor(),
         platform=platform.platform(),torch=torch.__version__,transformers=transformers.__version__,
         python=platform.python_version(),numpy=np.__version__,threads=torch.get_num_threads(),
         dtype=str(model.dtype),batch=BATCH,load_s=load_s,first100_ms=first,full_s=seconds,
         single_max_error=error,observations_ms=times,
         latency_ms={n:np.percentile([times[q][n] for q in sample],[50,95]).tolist() for n in DEPTHS}))
    print("Done",seconds,error)


if __name__ == "__main__":
    main()
