# Does combining keyword and semantic search improve retrieval?

**01.05 · Hybrid search with Reciprocal Rank Fusion (RRF)**

[Module](../) · [Previous lesson](../retrieval_benchmark/) · [Executed notebook](hybrid_search.ipynb) · [Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/hybrid_search/hybrid_search.ipynb) · [Website article](https://www.mingzetang.dev/lab/information-retrieval/hybrid-search)

If two engines agree on second place but disagree on first, which result should you show? Try the three-document example before examining the [measured results](results/summary.json).

    from information_retrieval.hybrid_search.rrf import fuse
    print(fuse([["X", "Y"], ["Z", "Y"]], k=60, depth=2, limit=3))

Y collects 2/62. Both X and Z collect 1/61. Y wins, X breaks the remaining tie by string order. If X alone is relevant, fusion loses the first-place hit. At depth one Y disappears. See [rrf.py](rrf.py) for the standard-library implementation.

## Protocol

[01.04](https://www.mingzetang.dev/lab/information-retrieval/retrieval-benchmark) supplies A (full BM25) and B (native MiniLM). Rebuild all 500 candidates per system and query from [BEIR](https://arxiv.org/abs/2104.08663) [SciFact](https://aclanthology.org/2020.emnlp-main.609/). The loader checks the archive hash. Keep all 300 test queries, 5,183 title-plus-abstract documents and 339 positive pairs. Use the [01.04 preprocessing and model](../retrieval_benchmark/), k1 1.2, b 0.75 and the pinned 384-dimensional mean-pooled, unit-normalised MiniLM with a 256-token limit. Check every positive position through 100 and every 01.04 metric within 1e-12 before fusion.

C adds 1/(60 + one-based rank) per appearance in the top 100 of either source. A missing document earns zero from that source. Keep up to 100 after sorting by decreasing score then ascending string ID. Duplicates within a source are errors. Exact score ties alone affect ordering. A tolerance of 1e-12 applies to metric comparisons. Equal weights 0.5 halve canonical scores but preserve order. Zero-weight lists contribute no candidates.

[01.03 scoring](../retrieval_evaluation/#scoring-contract) counts unjudged items as zero, divides AP by all positives and averages equally across queries. Primary NDCG@10 contrasts C−A and C−B use 10,000 paired resamples of whole query rows, seed 42. Evaluate both marginal 95% and Bonferroni 97.5% percentile intervals for the two planned comparisons. These are approximate intervals under exchangeable sampling. The 48 settings and 11 complementary weight pairs are exploratory. Avoid test-selected deployment claims. A rank constant smooths vote strength, depth gates each list, output count caps the fused list, and an evaluation cutoff limits scoring. For depth below 100, short lists receive no extra candidates.

## Reproduce from the repository root

Use a clean Python 3.14 CPU environment. The standalone fusion function needs no packages. The notebook includes measured inputs, the function and NumPy/Matplotlib analysis. For the benchmark, allow access to the original dataset and model downloads.

    python -m pip install -r information_retrieval/hybrid_search/requirements.txt
    python -m information_retrieval.hybrid_search.candidates
    python -m information_retrieval.hybrid_search.experiment
    python -m information_retrieval.hybrid_search.make_notebook
    python -m unittest discover -s information_retrieval/hybrid_search -v
    python tools/verify_notebooks.py

Set OMP_NUM_THREADS and MKL_NUM_THREADS to 2, OPENBLAS_NUM_THREADS to 1 and TOKENIZERS_PARALLELISM to false to mirror the Linux CI run. Use the CPU build of PyTorch. The runner records the platform and installed versions in summary.json. Model documents are encoded in batches of 16 and queries individually, with exhaustive dot products. To reuse [the frozen research lists](research/candidates.json.gz), skip candidates after installing dependencies. The experiment reads the archive for claims, qrels and overlap. It rewrites fixtures. Rebuild the notebook after changes. Use Python without optimisation to retain checks.

## Website handoff

All files below live in [results/](results/). Keep full floating-point precision for comparisons, rounding only for display. Document and claim IDs are strings. Positions start at one. Scores have no physical units.

| File | Contract |
|---|---|
| [summary.json](results/summary.json) | Provenance, column order and macro means by system. rr, ap and hit become MRR, MAP and hit rate when averaged. |
| [paired.json](results/paired.json) | comparisons keyed by baseline, C minus that baseline. delta, counts and intervals by metric. adjusted is the primary 97.5% interval. |
| [per_query.json](results/per_query.json) | Claim ID to outcome, lexical overlap, metric arrays in summary order and C−baseline delta arrays. |
| [index.json](results/index.json) | Claim ID to one of twelve explorer shards. Fetch only that shard. |
| explorer_00.json to explorer_11.json | Claim, relevant traces and full ordered A/B top hundreds. Reconstruct C from the two lists. Never infer rankings from positive positions alone. |
| [cases.json](results/cases.json) | First ascending string ID meeting each predicate. Categories can overlap. Leader and relevant traces contain ranks in A/B/C order, parts in A/B order and summed score. Null means beyond 500 for A/B or beyond 100 for C. Ranks over 100 contribute zero. |
| [groups.json](results/groups.json) | Group size, top-ten hit counts and mean NDCG@10. Low overlap means even the best judged paper covers less than half the distinct lexical query tokens. This diagnostic uses labels. |
| [grid.json](results/grid.json) | Candidate depth → constant → all macro metrics. Slice at depth 100 or constant 60 for one-dimensional experiments. |
| [weights.json](results/weights.json) | BM25 weight string 0.0 through 1.0 → means, MiniLM gets the complement, k=60 and depth=100. |
| [coverage.json](results/coverage.json) | Depth → pairs and means. Available and absent sum to 339. Kept and left_out count judged pairs at fused cutoffs. Gained/lost compare against each original full baseline at that cutoff. Mean size, shared count, Jaccard, union recall and an oracle NDCG@10 sorting available positives first. |

The oracle knows all judgements and uses the full ideal denominator. It bounds reordering the union, unlike the 01.04 selector restricted to two intact rankings. The [research archive](research/candidates.json.gz) contains both ordered top 500 lists and positive IDs per claim. It is unnecessary for the standard explorer. The notebook's example and credit curves are computed directly from the displayed equations.

## Sources and limits

- [Cormack, Clarke and Büttcher (2009)](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf) introduce equal rank votes. List truncation, weight choices and duplicate rejection are explicit conventions here.
- [Bruch, Gai and Ingber](https://arxiv.org/abs/2210.11934) compare score and rank fusion. This experiment does not evaluate score calibration or supervised fusion.
- [Elasticsearch RRF documentation](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion) describes production-specific rank windows. The local calculator permits windows smaller than the requested output.
- [SciFact via BEIR](https://huggingface.co/datasets/BeIR/scifact) by Wadden et al. and Thakur et al. Claim extracts, derived rankings and adapted dataset material retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Preserve attribution and mark modifications. Repository code uses [MIT](../../LICENSE). [Model terms](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) apply separately.

Sparse relevance labels cannot distinguish every useful paper from an irrelevant one. Neither performance on a single collection nor a parameter chosen after inspecting test results establishes superiority on another corpus.

[Next experiment · Cross-encoder reranking](../cross_encoder_reranking/)
