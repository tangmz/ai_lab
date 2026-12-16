"""Reproduce the six website queries on CPU. Use --json for machine output."""
import json
from pathlib import Path
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FIXTURE = json.loads((Path(__file__).parent / "data/scores.json").read_text(encoding="utf8"))
DOCUMENTS = FIXTURE["documents"]
QUERIES = FIXTURE["queries"]


def load_model():
    return SentenceTransformer(MODEL, revision=REVISION, device="cpu")


def encode(model, texts):
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    if vectors.shape != (len(texts), 384):
        raise ValueError("Expected one 384-dimensional vector per text")
    return vectors


def similarities(model, queries=QUERIES, documents=DOCUMENTS):
    vectors = encode(model, documents + queries)
    return vectors[len(documents):] @ vectors[:len(documents)].T


if __name__ == "__main__":
    scores = similarities(load_model())
    if "--json" in sys.argv:
        print(json.dumps(dict(documents=DOCUMENTS, queries=QUERIES, scores=scores.tolist()), indent=2))
    else:
        for query, row in zip(QUERIES, scores, strict=True):
            print(query)
            for i in np.argsort(-row, kind="stable"):
                print(f"  {row[i]:.4f}  {DOCUMENTS[i]}")
        print("Maximum absolute difference from ONNX:", np.max(abs(scores - FIXTURE["scores"])))
