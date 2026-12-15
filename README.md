# AI Engineering Lab

Learn how search algorithms rank results by working through the maths, running a small Python implementation and changing one assumption at a time. Created by [Ming Ze Tang](https://mingzetang.dev).

## How BM25 works

Why does **Belfast coffee** outrank **Coffee shops serving coffee near Belfast Central Station**? The second listing mentions coffee twice. With four documents and one adjustable length penalty, you can find the precise point where the winner changes.

[Read the notebook](information_retrieval/bm25/bm25.ipynb) · [Run in Google Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/bm25/bm25.ipynb) · [Inspect the ranker](information_retrieval/bm25/bm25.py)

| Listing | Default score | Rank with length penalty disabled |
| --- | ---: | ---: |
| Belfast coffee | 1.3198 | 2 |
| Coffee shops serving coffee near Belfast Central Station | 0.9970 | 1 |
| Belfast walking tours | 0.3973 | 3 |
| Tea and cakes | 0.0000 | 4 |

The notebook derives the scoring formula, plots both listings as the penalty changes and tests what happens when you edit a third listing. All four examples are fictional.

### Run locally

The ranker and tests use only the Python 3.10+ standard library. From an existing checkout start at the third command.

    git clone https://github.com/tangmz/ai_lab.git
    cd ai_lab
    python information_retrieval/bm25/bm25.py Belfast coffee
    python -m unittest discover -s information_retrieval/bm25 -v

Expect the short title first at 1.3198 and the station listing second at 0.9970. Scores depend on the collection. They are unsuitable as probabilities.

### Run the notebook

Colab needs no checkout. For local use, create an isolated environment with Python 3.14 (the tested notebook environment).

    python -m venv .venv

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux.

    python -m pip install -r requirements-notebook.txt
    python -m jupyterlab information_retrieval/bm25/bm25.ipynb

Choose **Restart Kernel and Run All Cells**. The curves should cross at approximately `b = 0.32576`. For a headless check, run `python tools/verify_notebooks.py`.

## Curriculum

| Area | First question | Status |
| --- | --- | --- |
| Information retrieval | [How does BM25 rank short and long documents?](information_retrieval/bm25/) | Lesson 01 |
| Entity resolution and relationship extraction | Do two names refer to the same company? | Planned |
| Knowledge graphs | Which paths support a claim? | Planned |
| Recommendation systems and ranking | How should we evaluate a shortlist? | Planned |
| Tabular machine learning | What information was available at prediction time? | Planned |
| Statistical and predictive modelling | How reliable is a forecast interval? | Planned |
| Generative AI | Which claims are grounded in retrieved evidence? | Planned |
| Agentic AI frameworks | When should an agent stop and ask for review? | Planned |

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
