"""Local SciFact retrieval. No judgements are read by this module."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from math import log1p
from pathlib import Path
from time import perf_counter as clock
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from ..retrieval_evaluation.evaluate import SHA, URL, tokens
from ..retrieval_evaluation.metrics import ordered
from ..retrieval_benchmark.benchmark import index
from ..hybrid_search.rrf import fuse
from ..semantic_search.semantic_search import MODEL, REVISION
from ..cross_encoder_reranking.score import MODEL as CE, REV
from ..scifact.catalogue import dump, read

FORMAT = [1, SHA, MODEL, REVISION, 256, 384, 1.2, 0.75]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Result:
    rank: int
    id: str
    title: str
    bm25: int | None
    dense: int | None
    original: int
    contributions: tuple
    logit: float | None


class SearchEngine:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self.cost = {}

    def model(self, pair):
        if pair not in self.models:
            start = clock()
            name, rev, factory = (
                (CE, REV, AutoModelForSequenceClassification)
                if pair
                else (MODEL, REVISION, AutoModel)
            )
            name = os.getenv("LOCAL_CE" if pair else "DENSE", name)
            tok = AutoTokenizer.from_pretrained(name, revision=rev)
            net = factory.from_pretrained(name, revision=rev).eval().to(self.device)
            self.models[pair] = tok, net
            self.cost["cross_load_s" if pair else "dense_load_s"] = clock() - start
        return self.models[pair]

    @torch.inference_mode()
    def infer(self, texts, query=None):
        pair = query is not None
        tok, net = self.model(pair)
        rows = []
        for i in range(0, len(texts), 16):
            batch = texts[i : i + 16]
            if pair:
                # Reserve room for at least one document token.
                if len(tok(query, truncation=False)["input_ids"]) > 509:
                    raise ValueError(
                        "Shorten the query to 507 WordPieces for reranking"
                    )
                x = tok(
                    [query] * len(batch),
                    batch,
                    padding=True,
                    truncation="only_second",
                    max_length=512,
                    return_tensors="pt",
                )
                out = net(**x.to(self.device)).logits[:, 0]
            else:
                x = tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to(self.device)
                mask = x.attention_mask.unsqueeze(-1)
                pooled = (net(**x).last_hidden_state * mask).sum(1) / mask.sum(1)
                out = torch.nn.functional.normalize(pooled)
            rows.append(out.cpu().numpy())
        return np.concatenate(rows)

    @classmethod
    def build(cls, directory, device=None):
        self = cls(device)
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        archive = Path(
            os.getenv("SCIFACT", Path(tempfile.gettempdir()) / "scifact03.zip")
        )
        if not archive.exists():
            with urlopen(URL, timeout=90) as response:
                archive.write_bytes(response.read())
        if digest(archive) != SHA:
            raise ValueError("SciFact checksum mismatch")
        with ZipFile(archive) as z:
            papers = {
                p["_id"]: [p["title"], p["text"]]
                for p in map(json.loads, z.open("scifact/corpus.jsonl"))
            }
        docs = {d: " ".join(v) for d, v in papers.items()}
        start = clock()
        dump(root / "papers.json", papers)
        self.cost["papers_s"] = clock() - start
        start = clock()
        dump(root / "bm25.json", index(docs))
        self.cost["bm25_s"] = clock() - start
        self.model(False)
        start = clock()
        np.save(root / "vectors.npy", self.infer(list(docs.values())))
        self.cost["vectors_s"] = clock() - start
        files = ["papers.json", "bm25.json", "vectors.npy"]
        dump(
            root / "manifest.json",
            dict(format=FORMAT, hashes={f: digest(root / f) for f in files}),
        )
        return dict(
            self.cost,
            bytes={f: (root / f).stat().st_size for f in files + ["manifest.json"]},
        )

    @classmethod
    def load(cls, directory, device=None):
        root = Path(directory)
        manifest = read(root / "manifest.json")
        if manifest["format"] != FORMAT or any(
            digest(root / f) != manifest["hashes"].get(f)
            for f in ("papers.json", "bm25.json", "vectors.npy")
        ):
            raise ValueError("Incompatible or damaged index. Rebuild it.")
        self = cls(device)
        self.papers = read(root / "papers.json")
        self.ids = list(self.papers)
        self.postings, self.penalty = read(root / "bm25.json")
        self.matrix = np.load(root / "vectors.npy", allow_pickle=False)
        if (
            self.matrix.shape != (5183, 384)
            or self.ids != list(self.penalty)
            or not np.allclose(np.linalg.norm(self.matrix, axis=1), 1, atol=1e-6)
        ):
            raise ValueError("Invalid index dimensions, alignment or normalisation")
        return self

    def lexical(self, terms):
        scores = dict.fromkeys(self.ids, 0.0)
        for term in terms:
            matches = self.postings.get(term, [])
            df = len(matches)
            weight = log1p((len(scores) - df + 0.5) / (df + 0.5))
            for d, f in matches:
                scores[d] += weight * f * 2.2 / (f + self.penalty[d])
        return scores

    def search(
        self,
        query,
        method="hybrid",
        rerank=False,
        candidate_depth=100,
        top_k=5,
        source_depth=100,
        rerank_depth=None,
        trace=None,
    ):
        last = clock()

        def mark(key):
            nonlocal last
            now = clock()
            if trace is not None:
                trace[key] = 1000 * (now - last)
            last = now

        n = candidate_depth if rerank_depth is None else rerank_depth
        if (
            not isinstance(query, str)
            or not query.strip()
            or method not in ("bm25", "dense", "hybrid")
        ):
            raise ValueError("Supply a non-empty query and a supported method")
        if any(
            type(x) is not int or x < 1
            for x in (top_k, n, candidate_depth, source_depth)
        ) or not (max(n, top_k) <= candidate_depth <= source_depth <= len(self.ids)):
            raise ValueError(
                "Require positive top_k and prefix <= pool <= source <= corpus"
            )
        terms = dict.fromkeys(tokens(query)) if method != "dense" else {}
        mark("prepare")
        a, b = [], []
        if method != "dense":
            a = ordered(self.lexical(terms))[:source_depth]
            mark("bm25")
        if method != "bm25":
            vector = self.infer([query])[0]
            mark("encode")
            b = ordered(dict(zip(self.ids, self.matrix @ vector)))[:source_depth]
            mark("dense")
        parts = {}
        if method == "hybrid":
            parts = {
                d: tuple(c)
                for d, _, c in fuse([a, b], depth=source_depth, limit=candidate_depth)
            }
            pool = list(parts)
            mark("fusion")
        else:
            pool = (a or b)[:candidate_depth]
        logits = {}
        final = pool.copy()
        if rerank:
            logits = dict(
                zip(
                    pool[:n],
                    map(
                        float,
                        self.infer([" ".join(self.papers[d]) for d in pool[:n]], query),
                    ),
                )
            )
            final[:n] = sorted(logits, key=logits.get, reverse=True)
            mark("rerank")
        ra, rb, rp = [{d: i for i, d in enumerate(row, 1)} for row in (a, b, pool)]
        results = [
            Result(
                i,
                d,
                self.papers[d][0],
                ra.get(d),
                rb.get(d),
                rp[d],
                parts.get(d, ()),
                logits.get(d),
            )
            for i, d in enumerate(final[:top_k], 1)
        ]
        mark("assemble")
        return results
