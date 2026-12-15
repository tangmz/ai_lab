# How BM25 works

[Worked notebook](bm25.ipynb) · [Open in Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/bm25/bm25.ipynb) · [Notebook setup](../../README.md#run-the-notebook)

Python 3.10+, standard library only. From this directory run

    python bm25.py Belfast coffee
    python -m unittest -v

Edit DOCUMENTS in bm25.py or import search(query, documents, k1=1.2, b=0.75).
Results contain (score, zero-based document index) in descending score order.
Use k1 >= 0 and 0 <= b <= 1. Try b=0 to see the longer listing win.
The example scans four invented listings and keeps zero scores for teaching.
Tokens are lowercase ASCII letters and digits, with each query token counted once.


## Reproduce the reversal

    from bm25 import DOCUMENTS, search

    for b in (0, 0.75):
        score, index = search("Belfast coffee", b=b)[0]
        print(b, DOCUMENTS[index], round(score, 4))

With length normalisation disabled, the station listing wins. At the default setting, the two-word title wins. The ranker breaks ties in input order. A zero score means no query term matched.
