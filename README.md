# AI Engineering Lab

Learn how search algorithms rank results by working through the maths, running a small Python implementation and changing one assumption at a time. Created by [Ming Ze Tang](https://mingzetang.dev).

## Module 01 — Information Retrieval

[Curriculum](CURRICULUM.md) · [Editorial guidelines](EDITORIAL_GUIDELINES.md) · [Module guide](information_retrieval/)

The first two tutorials share four fictional Belfast listings. The third extends them and evaluates BM25 on SciFact. Start with the length penalty in BM25, then change the query to a word that never appears in the collection.

| Tutorial | Article | Python | Notebook | Run |
| --- | --- | --- | --- | --- |
| 01 · BM25 | [Why does BM25 prefer the shorter result?](https://www.mingzetang.dev/lab/information-retrieval/bm25) | [Ranker](information_retrieval/bm25/bm25.py) | [Worked example](information_retrieval/bm25/bm25.ipynb) | [Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/bm25/bm25.ipynb) |
| 02 · Semantic search | [Can you find coffee by searching for espresso?](https://www.mingzetang.dev/lab/information-retrieval/semantic-search) | [Encoder and scoring](information_retrieval/semantic_search/semantic_search.py) | [Worked example](information_retrieval/semantic_search/semantic_search.ipynb) | [Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/semantic_search/semantic_search.ipynb) |
| 03 · Retrieval evaluation | [How do we know whether a search engine is actually good?](https://www.mingzetang.dev/lab/information-retrieval/retrieval-evaluation) | [Evaluator](information_retrieval/retrieval_evaluation/) | [Worked example](information_retrieval/retrieval_evaluation/retrieval_evaluation.ipynb) | [Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/retrieval_evaluation/retrieval_evaluation.ipynb) |
| 04 · Retrieval benchmark | [When does keyword search beat semantic search?](https://www.mingzetang.dev/lab/information-retrieval/retrieval-benchmark) | [Benchmark](information_retrieval/retrieval_benchmark/) | [Worked example](information_retrieval/retrieval_benchmark/retrieval_benchmark.ipynb) | [Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/retrieval_benchmark/retrieval_benchmark.ipynb) |
| 05 · Hybrid search | [Does combining keyword and semantic search improve retrieval?](https://www.mingzetang.dev/lab/information-retrieval/hybrid-search) | [RRF](information_retrieval/hybrid_search/) | [Worked example](information_retrieval/hybrid_search/hybrid_search.ipynb) | [Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/hybrid_search/hybrid_search.ipynb) |
| 06 · Reranking | Why retrieve 100 documents just to return five? ([Article](https://www.mingzetang.dev/lab/information-retrieval/cross-encoder-reranking)) | [Implementation](information_retrieval/cross_encoder_reranking/) | [Notebook](information_retrieval/cross_encoder_reranking/reranking.ipynb) | [Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/cross_encoder_reranking/reranking.ipynb) |
| 07 · Capstone | How do you build a hybrid search engine from scratch? (Article forthcoming) | [Search engine](information_retrieval/hybrid_search_engine/) | [Notebook](information_retrieval/hybrid_search_engine/engine.ipynb) | [Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/hybrid_search_engine/engine.ipynb) |

### Tutorial 01 · BM25

Why does **Belfast coffee** outrank **Coffee shops serving coffee near Belfast Central Station**? The second listing mentions coffee twice. With four documents and one adjustable length penalty, you can find the precise point where the winner changes.

[Read the notebook](information_retrieval/bm25/bm25.ipynb) · [Run in Google Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/bm25/bm25.ipynb) · [Inspect the ranker](information_retrieval/bm25/bm25.py)

| Listing | Default score | Rank with length penalty disabled |
| --- | ---: | ---: |
| Belfast coffee | 1.3198 | 2 |
| Coffee shops serving coffee near Belfast Central Station | 0.9970 | 1 |
| Belfast walking tours | 0.3973 | 3 |
| Tea and cakes | 0.0000 | 4 |

The notebook derives the scoring formula, plots both listings as the penalty changes and tests what happens when you edit a third listing. All four examples are fictional.

#### Run locally

The ranker and tests use only the Python 3.10+ standard library. From an existing checkout start at the third command.

    git clone https://github.com/tangmz/ai_lab.git
    cd ai_lab
    python information_retrieval/bm25/bm25.py Belfast coffee
    python -m unittest discover -s information_retrieval/bm25 -v

Expect the short title first at 1.3198 and the station listing second at 0.9970. Scores depend on the collection. They are unsuitable as probabilities.

### Tutorial 02 · Semantic search

For *espresso*, the station shop beats the tea shop by just 0.0154. For *flat white*, it finishes last. [Run MiniLM on CPU](information_retrieval/semantic_search/) to check all 24 website scores and try a one-word query expansion.

### Run the notebook

Colab needs no checkout. For local use, create an isolated environment with Python 3.14 (the tested notebook environment).

    python -m venv .venv

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux.

    python -m pip install -r requirements-notebook.txt
    python -m pip install -r information_retrieval/semantic_search/requirements.txt
    python -m pip install -r information_retrieval/retrieval_evaluation/requirements.txt
    python -m pip install -r information_retrieval/retrieval_benchmark/requirements.txt
    python -m pip check
    python -m jupyterlab

For BM25 alone, install only the shared notebook requirements. Open any notebook and choose **Restart Kernel and Run All Cells**. The BM25 curves cross near `b = 0.32576`. The semantic notebook checks the model against the website fixture. Its first run needs internet access for the model download.

With all dependencies installed, run the full suite from the repository root.

    python -m unittest discover -s information_retrieval/bm25 -v
    python -m unittest discover -s information_retrieval/semantic_search -v
    python -m unittest discover -s information_retrieval/retrieval_evaluation -v
    python information_retrieval/retrieval_evaluation/evaluate.py
    python -m unittest discover -s information_retrieval/retrieval_benchmark -v
    python -m unittest discover -s information_retrieval/hybrid_search -v
    python -m unittest discover -s information_retrieval/cross_encoder_reranking -v
    python tools/verify_notebooks.py

## Maintaining a lesson

Use `<subject>/<lesson>/` for each lesson. Follow [the BM25 example](information_retrieval/bm25/) and keep the files learners need together.

| File | Purpose |
| --- | --- |
| `README.md` | State the question, run command and expected result |
| `<lesson>.py` | Provide a runnable reference implementation |
| `<lesson>.ipynb` | Show the derivation, executed examples and an experiment |
| `test_*.py` | Check worked results, edge cases and agreement with the notebook |

Keep shared checks in [tools/](tools/). Use small, inspectable datasets and document tie handling and failure cases. Run the tests from the lesson directory before submitting changes. For notebook changes, restart and run all cells, save the outputs, then run the headless check from the repository root.

The notebook requirements pin direct dependencies. Transitive versions can change. When updating pins, install in a fresh environment and run `python -m pip check` before executing the notebooks.

The optional [browser parity check](tools/check_parity.py) requires Node.js 24 and the companion MingZeTangHero checkout alongside this repository. The lessons and their tests run independently.

## Licence

[MIT](LICENSE) covers the Python code, notebooks and documentation. Retain the copyright and licence notice when redistributing substantial portions.
