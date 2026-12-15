"""Tiny BM25 search engine. Run with Python 3.10+."""
import math
import re
import sys

DOCUMENTS = [
    "Belfast coffee",
    "Coffee shops serving coffee near Belfast Central Station",
    "Belfast walking tours",
    "Tea and cakes",
]


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def search(query, documents=DOCUMENTS, k1=1.2, b=0.75):
    corpus = [tokens(doc) for doc in documents]
    n = len(corpus)
    average = sum(map(len, corpus)) / max(n, 1) or 1
    weights = {}
    for term in dict.fromkeys(tokens(query)):
        df = sum(term in doc for doc in corpus)
        weights[term] = math.log1p((n - df + 0.5) / (df + 0.5))

    def score(doc):
        penalty = k1 * (1 - b + b * len(doc) / average)
        total = 0
        for term, idf in weights.items():
            count = doc.count(term)
            if count:
                total += idf * count * (k1 + 1) / (count + penalty)
        return total

    results = [(score(doc), i) for i, doc in enumerate(corpus)]
    return sorted(results, key=lambda row: -row[0])


if __name__ == "__main__":
    for value, index in search(" ".join(sys.argv[1:]) or "Belfast coffee"):
        print(f"{value:.4f}  {DOCUMENTS[index]}")
