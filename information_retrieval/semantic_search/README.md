# Can you find coffee by searching for espresso?

Module 01 · Information Retrieval · Tutorial 02

[Article](https://www.mingzetang.dev/lab/information-retrieval/semantic-search) · [Worked notebook](semantic_search.ipynb) · [Open in Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/semantic_search/semantic_search.ipynb) · [Previous lesson](../bm25/)

Neither *espresso* nor *flat white* occurs in our four fictional titles. BM25 returns four zeros for each query. MiniLM retrieves both coffee listings first for *espresso*. For *flat white*, the station shop falls behind even the walking tour.

The notebook reconstructs mean pooling from token states, derives cosine similarity, compares both rankings and tests how changing a single word affects retrieval. Try predicting the second result before running each query.

## Reproduce the experiment

From the repository root, use Python 3.14 and a fresh environment. The first run downloads the pinned model from Hugging Face. Keep the default model cache outside the checkout. No GPU or API key is required.

    python -m venv .venv

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux.

    python -m pip install -r information_retrieval/semantic_search/requirements.txt
    python information_retrieval/semantic_search/semantic_search.py
    python -m unittest discover -s information_retrieval/semantic_search -v

Use `--json` for the six query rows in original document order. The script reads the titles and queries from [the article fixture](data/scores.json) and computes new scores from the model. Keep this independent ONNX reference unchanged.

For local notebooks, add the shared dependencies and select the environment's kernel.

    python -m pip install -r requirements-notebook.txt
    python -m pip check
    python -m jupyterlab information_retrieval/semantic_search/semantic_search.ipynb

In Colab, choose a CPU runtime and run all cells. The notebook includes the four titles, reference scores and Tutorial 01 ranker. Colab supplies its own scientific Python stack, so use the local pins to reproduce the tested environment.

## Numerical agreement

[all-MiniLM-L6-v2 at revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) produces 384 coordinates. We average over non-padding positions, normalise to unit L2 length and multiply query rows by transposed document rows.

On Windows with Python 3.14.3, the PyTorch CPU run differed from the website's CPU ONNX scores by at most **2.384185791015625e-7** across all 24 entries. All six complete orders and all four-decimal displays agreed. The residuals are consistent with float32 rounding and differing operation order across runtimes. The tests use absolute tolerance `1e-5`, zero relative tolerance and an independent ranking check. Even two errors of that size cannot explain the 0.003593 gap between the tour and station for *flat white*.

## Separate query expansion experiment

| Query | Short coffee title | Station shop | Walking tour | Tea shop |
| --- | ---: | ---: | ---: | ---: |
| flat white | 0.2351 | 0.0548 | 0.0584 | 0.2104 |
| flat white coffee | 0.5342 | 0.4121 | 0.0269 | 0.3108 |
| coffee | 0.6713 | 0.5092 | 0.1129 | 0.4599 |

The extra word moves the station shop from fourth to second. The category alone gives the same order. Neither title tells us whether the shop serves a flat white. The extra queries stay outside the benchmark.

The [repository MIT licence](../../LICENSE) covers the lesson. Model weights are downloaded separately under the terms on the model card.
