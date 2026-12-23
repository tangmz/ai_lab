"""Optional single-worker local API."""

import os
from threading import Lock
from fastapi import FastAPI, HTTPException, Query
from . import SearchEngine, Result

app = FastAPI()
lock = Lock()
engine = None


@app.get("/search")
def search(
    query: str = Query(min_length=1, max_length=2000),
    method: str = "hybrid",
    top_k: int = 5,
    rerank_depth: int | None = None,
    candidate_depth: int = 100,
    source_depth: int = 100,
) -> list[Result]:
    global engine
    with lock:
        if engine is None:
            engine = SearchEngine.load(os.getenv("SEARCH_INDEX", "indexes/scifact"))
        try:
            return engine.search(
                query,
                method,
                rerank_depth is not None,
                candidate_depth,
                top_k,
                source_depth,
                rerank_depth,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
