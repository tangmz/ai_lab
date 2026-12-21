# When does keyword search beat semantic search?

[Module 01](../) · 01.04 · [Article](https://www.mingzetang.dev/lab/information-retrieval/retrieval-benchmark) · [Notebook](retrieval_benchmark.ipynb) · [Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/retrieval_benchmark/retrieval_benchmark.ipynb) · [Previous experiment](https://www.mingzetang.dev/lab/information-retrieval/retrieval-evaluation)

Would you replace BM25 if a dense model found papers the lexical system missed? First count the losses in the other direction. The notebook starts from paired observations and runs offline. The two Python entry points below reproduce the retrieval itself.

## Evidence

Full BM25 averaged 0.66046 NDCG@10 against 0.64508 for native MiniLM. B−A was −0.01538 (−2.33%), with a paired 95% interval of [−0.05346, +0.02222]. This does not establish a winner. Among 89 claims sharing less than half their vocabulary with even the closest positive, MiniLM averaged 0.4259 against BM25's 0.2839. The remaining 211 reversed the ordering, 0.7375 versus 0.8193. This split uses known positives and cannot route a new query.

| System | NDCG@10 | MRR@10 | Recall@10 | Recall@100 | Median ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| A | .66046 | .62697 | .78761 | .88589 | 7.159 | 13.692 |
| B | .64508 | .60472 | .78333 | .92500 | 10.582 | 14.999 |
| C | .63405 | .60028 | .75494 | .87189 | 5.755 | 10.206 |
| D | .65944 | .61348 | .81000 | .93333 | 10.458 | 15.248 |

The 256-token limit affects 3,681 papers. D generates 9,794 windows. Its mean gain over B is 0.01436 [−0.00665, 0.03582]. C−A is −0.02642 [−0.04435, −0.00986]. The latter measures the cost of shortening BM25's corpus. It cannot identify the effect of a longer encoder.

A wins 73 queries, B wins 68 and 159 tie on NDCG@10. Each finds unique positives within ten on claims the other misses (27 A-only and 23 B-only). Choosing the better intact list after seeing judgements yields 0.75172, an unattainable selector oracle without labels. Candidate union recall is 0.875 at up to 20 slots. It is not a ten-result ranking.

Validation reproduced the published BM25 per-query results. Double-precision scikit-learn cosine agreed with the exhaustive float32 scores within 1.90e-7 and reproduced all 300 ordered top tens and top-100 sets for both dense systems.

## Protocol fixed before evaluation

Use the [01.03 loader and metrics](../retrieval_evaluation/) and identical [BEIR SciFact archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) with SHA-256 `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`. The 5,183 titles joined to abstracts with one space compete for each of 300 test claims. All 339 judgements are positive. Unjudged items get zero. Use ascending string document IDs for exact score ties and retain 100. No test-set tuning.

| System | Indexed material | Retrieval |
|---|---|---|
| A | Complete documents | [01.01 BM25](../bm25/) via 01.03 |
| B | First 254 WordPieces | [01.02 MiniLM](../semantic_search/), one vector |
| C | Same visible source prefix as B | Rebuild BM25, including document frequencies and mean length |
| D | All 254-piece windows, stride 206 | Highest cosine per document, a diagnostic |

A and C use lowercase ASCII letter/digit runs, distinct query terms, k1 = 1.2, b = 0.75 and ln(1 + (N − df + 0.5)/(df + 0.5)). Both timed implementations are checked against the original full rankings to depth 100. An exact prefix can end inside a lexical word. C slices through the exclusive character offset of the last retained piece. Short texts remain intact. Lexical token boundaries and WordPiece continuations still differ.

B and D use [all-MiniLM-L6-v2 at the pinned revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). Disable saved truncation and padding before counting. Lengths include CLS and SEP. Use original piece IDs, add both special tokens for every window, mask padding, mean-pool the final states and apply L2 normalisation. Float32 exhaustive dot products compare 384 coordinates. D reuses the first window. Its 48-piece overlap protects context at boundaries but repeated evidence and extra draws favour longer documents. D can promote competing documents even for queries with only short positives.

**Primary comparison** is B minus A in macro NDCG@10 with linear gain, base-two log discount and ideal ranking over all qrels. AP@100 divides by all positives. See [01.03](../retrieval_evaluation/#scoring-contract) for edge cases. Bootstrap complete query rows in sorted string ID order with replacement 10,000 times, NumPy default_rng seed 42. Report marginal 95% percentile intervals. A primary interval excluding zero supports a directional difference under exchangeable query sampling. Other contrasts and overlapping groups are exploratory without multiplicity correction. Intervals omit annotation error, model choice and domain shift.

## Reproduction

From repository root, activate a fresh Python 3.14 environment. Use the CPU build of PyTorch. Allow network access for the first model and archive downloads. On PowerShell run

    python -m pip install -r requirements-notebook.txt -r information_retrieval/retrieval_benchmark/requirements.txt
    $env:OMP_NUM_THREADS="6"
    $env:MKL_NUM_THREADS="6"
    $env:OPENBLAS_NUM_THREADS="1"
    $env:TOKENIZERS_PARALLELISM="false"
    python information_retrieval/retrieval_evaluation/evaluate.py
    python -m information_retrieval.retrieval_benchmark.encode_corpus
    python -m information_retrieval.retrieval_benchmark.benchmark
    python -m unittest discover -s information_retrieval/retrieval_benchmark -v
    python tools/verify_notebooks.py

On Unix set the same variables using export. Run with assertions enabled. The encoder writes temporary arrays and offsets to the system temporary directory under lab04. Regenerate them before running the second command. The runner overwrites the seven results files. Compare the resulting diff with the published evidence. Machine timings will change. The notebook contains a frozen extract of the published run. The tests can also run directly against the checked-in files without inference.

### Timing boundaries

Windows 11, Intel Core Ultra 7 255HX, CPython 3.14.3, PyTorch 2.15.0 CPU, NumPy 2.5.5, scikit-learn 1.8.0. Six Torch intra-op threads, OpenBLAS requested at one thread. Document batches of 16 sorted by length. Startup separates model load from local cache and first one-query encoding, excluding imports and downloads. Tokenisation and splitting are shared. D embedding cost includes B plus remaining windows. Build times exclude serialisation, validation and I/O.

Five unmeasured warm-up requests per system precede one sequential pass of 300 queries, batch one, sorted by ID. Wall-clock total starts with raw text and ends with 100 ordered IDs. B and D also report encoding and search separately. Their quantiles need not add. Lexical bytes measure a protocol-5 pickle of postings and penalties. Dense bytes count vector buffers only, excluding model, identifiers, offsets and runtime overhead. RSS snapshots cover entire processes and include shared or intermediate objects. They cannot isolate incremental or peak memory. CPU timings are descriptive and order-dependent.

## Website data dictionary

All paths below are relative to [results/](results/). Keep IDs as strings, rank from one, round only for display. Scores and diagnostics derive from measured rankings. No simulated observations.

| File | Keys and interpretation |
|---|---|
| [benchmark_summary.json](results/benchmark_summary.json) | SHA, split, metric column order, macro means by system and group sizes with mean NDCG@10 |
| [per_query_metrics.json](results/per_query_metrics.json) | Query ID → aligned metric arrays in summary order, retrieved positive ID → rank maps, length and feature fields, winner, outcome, common count, Jaccard, oracle and union recall |
| [paired_bootstrap.json](results/paired_bootstrap.json) | comparisons[left-right][metric] → signed delta, relative fraction of right mean, interval on absolute scale |
| [token_analysis.json](results/token_analysis.json) | Counts including special tokens, histogram keyed by total token length and chunk_counts keyed by windows per paper |
| [complementarity.json](results/complementarity.json) | Winner counts with 1e-12 tie tolerance, separate hit counts, mean intersection size, mean per-query Jaccard, mean oracle and macro union recall at equal input depths |
| [performance.json](results/performance.json) | Seconds for preparation and builds, bytes for storage and RSS, milliseconds for warm quantiles, independent score and ranking checks |
| [case_studies.json](results/case_studies.json) | One case per hit outcome nearest its median signed B−A NDCG difference, then ascending query ID. Includes both top tens, positive IDs and per-query fields. Resolve text from the verified archive. |

**Group rules.** Each group has an other_ complement. Rare means a query token appears in 1–5 full documents. Abbreviation marks a standalone 2–8 letter uppercase string. Identifier marks a mixed alphanumeric word. Exact identifier requires a shared lowercase ASCII alphanumeric token containing letters and digits in a judged positive. These proxies include false matches and miss many names. Number means any digit. Negation recognises no, not, never, without, neither or nor. Low overlap means even the best positive covers less than half the distinct lexical query tokens. Long query means over 24 tokens including special tokens. Any long, all long, mixed and all short refer to positives beyond the native 256-token boundary. Features requiring judgements are retrospective, unavailable for routing a new query.

[Wadden et al., SciFact](https://aclanthology.org/2020.emnlp-main.609/) via [BEIR](https://github.com/beir-cellar/beir). The [dataset card](https://huggingface.co/datasets/BeIR/scifact) specifies [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Preserve attribution and share-alike terms for adapted data, including the derived ID and hit extracts. Code uses the repository MIT licence. Model terms are on its model card.

[Next experiment · Hybrid search](../hybrid_search/)
