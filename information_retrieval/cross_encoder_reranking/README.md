# Why retrieve 100 documents just to return five?

[Module 01](../) · 01.06 · [Previous article](https://www.mingzetang.dev/lab/information-retrieval/hybrid-search) · [Notebook](reranking.ipynb) · [Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/cross_encoder_reranking/reranking.ipynb) · [Article](https://www.mingzetang.dev/lab/information-retrieval/cross-encoder-reranking)

For the claim “Ribosomopathies have a low degree of cell and tissue specific pathology.” the paper *Ribosome-Mediated Specificity in Hox mRNA Translation and Vertebrate Tissue Patterning* moves from 39th to fourth. Does that rescue justify running the model on 100 papers for every claim?

## Results

With 100 candidates the [cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) raised mean NDCG@10 from 0.68261 to 0.68942. The paired difference was +0.00681, with a 95% interval of [−0.02222, +0.03580]. The experiment did not establish an improvement. Across 300 claims, 57 improved, 188 tied and 55 declined. Within five results, 13 claims gained a hit and 17 lost their last hit.

| Prefix | Claims with evidence in prefix | Hits at five | NDCG@10 | Oracle@10 | Median / P95 ms |
|---:|---:|---:|---:|---:|---:|
| Unchanged RRF | 287 of 300 at 100 | 233 | .68261 | — | — |
| 5 | 233 | 233 | .69258 | .78048 | 21.67 / 26.12 |
| 10 | 248 | 235 | .68823 | .81461 | 38.37 / 42.30 |
| 20 | 264 | 228 | .69168 | .87141 | 78.82 / 85.14 |
| 50 | 282 | 229 | .69438 | .93784 | 198.30 / 213.19 |
| 100 | 287 | 229 | .68942 | .95494 | 387.56 / 419.45 |

Of 339 judged pairs, nine were missing from both source windows and six more fell outside the fused 100. Of the 324 available, the model put 246 in the first five. Relative to RRF it gained 19 pairs and lost 25. A position outside the display window differs from a missing candidate. The prefix oracle moves judged papers first within that prefix and leaves the tail untouched. Increasing the budget raises its ceiling but can demote useful papers. The five-paper prefix cannot add a hit at five. All depth comparisons are exploratory.

## Reproduction

From the repository root, use Python 3.14 in an isolated environment. Install a suitable PyTorch build first. For the measured CUDA 13.0 build use the first command below. CPU users can skip that command and install the requirements directly.

    python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
    python -m pip install -r information_retrieval/cross_encoder_reranking/requirements.txt
    python -m information_retrieval.scifact.catalogue
    python -m information_retrieval.cross_encoder_reranking.score
    python -m information_retrieval.cross_encoder_reranking.evaluate
    python -m information_retrieval.cross_encoder_reranking.make_notebook
    python -m unittest discover -s information_retrieval/cross_encoder_reranking -v

Skip score to reuse the frozen 30,000 logits. The notebook runs offline with NumPy and Matplotlib. Use a separate environment for older lessons with different Torch pins. See the [protocol](PROTOCOL.md) and [shared catalogue](../scifact/) for the evaluation contract and data attribution.

[01.05](../hybrid_search/) supplies the original ordered lists. RRF uses k=60, depth 100 per list and 100 outputs. Pass the claim as sequence one and title, one space and abstract as sequence two. Truncate only the paper on the right to fit 512 positions including boundary tokens. Sort descending raw logits with stable ties, preserving the original tail. Reuse the same scores across prefix sizes. No test tuning. Queries receive equal weight. The paired percentile interval uses 10,000 resamples in lexical query-ID order, seed 42. It excludes label, model-selection and domain uncertainty.

Measured on an NVIDIA GeForce RTX 5060 Laptop GPU with FP32, batch 16, eight Torch CPU threads. The full pass took 115.74 seconds. Separate timings used 30 sampled queries, rotated depth order and four 100-pair warm-ups including the first request. These local timings exclude retrieval and network overhead. Do not infer production latency. Single-pair checks differed from batched scores by at most 0.00000287. The local snapshot matched the pinned model weight SHA-256 821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae.

## Website data

- [Summary](results/summary.json) contains baseline, depth metrics, candidate recall, oracle, counts and paired intervals. Counts of wins and losses refer to NDCG@10 with 1e-12 tie tolerance. Rescues and drops refer to first or last hits at five.
- [Cases](results/cases.json) provides original claims, titles, positive flags, one-based before/after positions and logits. Null denotes absence from the 100. The first qualifying claim by string ID illustrates each outcome.
- [Query shards](results/) run from queries_00.json to queries_11.json. Each contains 25 claims ordered by string ID. Join order to [titles](../scifact/v1/titles.json) and [claims](../scifact/v1/claims.json). The array in [logits](results/logits.json) for each claim aligns exactly with order. Sort the first n entries stably by descending logit and append the untouched remainder. Preserve full precision.
- [Performance](results/performance.json) contains software versions, load and full-run seconds, warm observations and [median, P95] milliseconds. First-pass model loading used cached files.

[Passage re-ranking with BERT](https://arxiv.org/abs/1901.04085) · [Model card and Apache 2.0 terms](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) · [SciFact data and CC BY-SA 4.0 attribution](../scifact/). The model was trained for MS MARCO ranking. Its logits are not evidence verdicts.

[Next · Build a hybrid search engine](../hybrid_search_engine/)
