# How do we know whether a search engine is actually good?

[Module 01](../) · 01.03 · [Notebook](retrieval_evaluation.ipynb) · [Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/retrieval_evaluation/retrieval_evaluation.ipynb) · [Article](https://www.mingzetang.dev/lab/information-retrieval/retrieval-evaluation)

Two lists contain the same three results. Moving the espresso bar from first to third leaves recall at 1 and changes NDCG@3 from 0.9468 to 0.5741. Try B1 and B2 in the notebook. Then ask how often a scientific search engine returns any judged evidence within ten results.

## Reproduce

From the root, activate a fresh Python 3.14 environment as described in the [setup guide](../../README.md).

    python -m pip install -r requirements-notebook.txt -r information_retrieval/retrieval_evaluation/requirements.txt
    cd information_retrieval/retrieval_evaluation
    python -m unittest -v
    python evaluate.py
    python -m jupyterlab retrieval_evaluation.ipynb

The notebook embeds the evaluator, fictional inputs and compact measured hit positions. It runs offline with NumPy and Matplotlib and recomputes the scores and intervals. The first CLI run or integration test downloads [scifact.zip](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) to the system temporary directory as `scifact03.zip`. To work offline, prepopulate that path. The runner also accepts `--archive PATH`. It checks SHA-256 before reading and compares all four result files by default. Use `--write` only to regenerate them intentionally. Float equality checks target this pinned environment. Investigate platform differences before replacing any fixture.

## Held-out experiment

We used the [BEIR](https://github.com/beir-cellar/beir) packaging of [SciFact, Wadden et al.](https://aclanthology.org/2020.emnlp-main.609/). The [dataset card](https://huggingface.co/datasets/BeIR/scifact) lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Attribute the source and preserve those terms for adapted dataset material, including the hit-position extract. The repository MIT licence covers our code. No papers, claim text or archive are distributed.

The archive is identified by SHA-256 `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`. It contains 5,183 documents and 1,109 queries. Train has 809 queries and 919 positive pairs. Test has 300 queries and 339 positive pairs. Both files contain only label 1. We evaluated test once per reproduction with fixed settings inherited from [01.01](../bm25/). No tuning or split selection used the scores.

Join title, a space and abstract. Lowercase and extract `[a-z0-9]+` runs for both sides. Keep stop words and count each distinct query term once. No stemming. For document frequency df and collection size N, use ln(1 + (N − df + 0.5)/(df + 0.5)), k1 = 1.2 and b = 0.75. Accumulate postings, sort all documents by descending score then ascending string ID, including zero scores, and retain 100. The earlier four-title demo used input order for ties.

Measured on Windows 11 build 26300, Intel Core Ultra 7 255HX, CPython 3.14.3 and NumPy 2.5.5. Index construction plus retrieval for 300 queries took 2.183340 s and 2.518647 s on two runs, excluding input, scoring metrics and resampling. These local wall times do not predict service latency.

| k | Precision | Recall | Hit rate | MRR | MAP | Mean DCG | NDCG |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | .53333 | .51483 | .53333 | .53333 | .51483 | .53333 | .53333 |
| 3 | .24000 | .67900 | .70000 | .60833 | .59219 | .64325 | .61962 |
| 5 | .15667 | .72428 | .74667 | .61883 | .60367 | .66921 | .63847 |
| 10 | .08700 | .78761 | .80667 | .62697 | .61405 | .69710 | .66046 |
| 100 | .01003 | .88589 | .89333 | .63116 | .61951 | .72598 | .68335 |

The median RR@10 is 1 because 160 queries succeed immediately. The mean includes 58 misses and 82 later hits. Of 300 queries, 277 have one positive. Hit and recall coincide on those queries, as do RR and AP at equal cutoffs. These outcomes describe judged evidence retrieval. They cannot establish user satisfaction, claim truth or superiority over another engine.

## Website data dictionary

Paths are relative to this lesson. Keep IDs as strings, ranks one-based and scores unrounded until display.

| File | Fields and use |
|---|---|
| [data/belfast_judgements.json](data/belfast_judgements.json) | Fictional documents by stable ID, scale indexed 0–3 and queries by ID with text, grades and per-title reasons. All judgements are illustrative. |
| [data/example_rankings.json](data/example_rankings.json) | Ordered cases with ID, query ID, k and ranking. Apply options globally. A–G isolate changes, short and empty test display budgets, remaining cases cover the other intents. |
| [results/belfast_metrics.json](results/belfast_metrics.json) | Computed outputs by case ID. Compare all seven fields using absolute tolerance 1e-12. Reset both ranking and labels between cases. |
| [results/scifact_metrics.json](results/scifact_metrics.json) | Source, hash, parameters, split counts as [queries, pairs], positive-count histogram, means and medians keyed by metric@k. |
| [results/scifact_per_query.json](results/scifact_per_query.json) | Test query ID to relevant count, retrieved positive document IDs mapped to ranks through 100, and computed metrics. Absent positives contribute zero. |
| [results/bootstrap_intervals.json](results/bootstrap_intervals.json) | Each metric maps to [lower, upper] for a marginal 95% percentile interval. Seed 42, NumPy default_rng, sorted string query IDs, 10,000 draws of 300 whole queries with replacement. |

### Scoring contract

Use [metrics.py](metrics.py) independently of retrieval. Pass dictionaries keyed by the same query IDs to `evaluate(rankings, judgements)`. Call `macro(list(rows.values()))` for equal query weights. For paired intervals call `bootstrap(rows_a, rows_b)` on matching queries, giving A minus B. Query sampling assumes exchangeability. It omits assessor uncertainty, domain shift and dependence among related claims.

- Reject duplicate document IDs even below the cutoff. Missing query keys are errors. Supply an explicit empty list or dictionary when appropriate. Unjudged documents take a slot and earn zero.
- Count grades at least 2 in Belfast and 1 in SciFact. Divide hits by k for precision even on short lists. Divide by all relevant documents for recall. Hit is 1 for any success. RR is the inverse first hit rank. AP sums precision at each hit through k and divides by **all** known positives. The optional capped denominator uses min(k, positives). Mean hit, RR and AP yield hit rate, MRR and MAP.
- Divide gain at rank i by log2(i + 1). Belfast uses 2^grade − 1, SciFact uses grade. Normalise DCG by sorting all judged grades descending through k. Binary thresholds do not alter graded gains. A zero denominator yields zero. Empty rankings score zero.
- [pytrec_eval](https://github.com/cvangysel/pytrec_eval) via pytrec-eval-terrier 0.5.11 receives strictly decreasing surrogate scores after truncation. This preserves our ties and makes full-list map and recip_rank match our cutoff definitions. Its NDCG uses linear gain, so pre-transform grades once for exponential comparisons. The largest error in 7,500 comparisons was 5.55 × 10⁻¹⁷. Hit flags also agreed.

For a final check, move the strongest espresso match in B2 up one place. Predict which binary metrics stay fixed before recomputing graded gain.
