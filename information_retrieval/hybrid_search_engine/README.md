# How do you build a hybrid search engine from scratch?

[01.07 · Module capstone](../) · [Previous article](https://www.mingzetang.dev/lab/information-retrieval/cross-encoder-reranking) · [Notebook](engine.ipynb) · [Colab](https://colab.research.google.com/github/tangmz/ai_lab/blob/main/information_retrieval/hybrid_search_engine/engine.ipynb) · Article forthcoming

For “Ribosomopathies have a low degree of cell and tissue specific pathology.”, would you pay to rerank twenty results? The judged paper *Ribosome-Mediated Specificity in Hox mRNA Translation and Vertebrate Tissue Patterning* starts at 39. Only a deeper prefix can bring it into the first five. [Follow the paper](lesson.md) and decide whether that rescue justifies a second model for every request.

## Run from the repository root

Use Python 3.14 in a fresh virtual environment. Install the matching PyTorch wheel for your hardware if using CUDA. The first build downloads the checksum-verified BEIR archive and pinned encoder. First reranking downloads the second model. Set SCIFACT to a local archive if needed. Leave DENSE and LOCAL_CE unset unless pointing at verified local snapshots of the exact revisions. Rebuild into a fresh directory before switching readers. Building again overwrites index files.

~~~sh
python -m venv .venv
# Activate with source .venv/bin/activate or .venv\Scripts\Activate.ps1
python -m pip install -r information_retrieval/hybrid_search_engine/requirements.txt
python -m information_retrieval.hybrid_search_engine build indexes/scifact
python -m information_retrieval.hybrid_search_engine search indexes/scifact "How does sleep deprivation affect memory?" --method hybrid --source 100 --pool 50 --rerank 10 -k 5
~~~

~~~python
from information_retrieval.hybrid_search_engine import SearchEngine
engine = SearchEngine.load("indexes/scifact")
for result in engine.search("How does sleep deprivation affect memory?",
                            method="hybrid", candidate_depth=50,
                            rerank=True, rerank_depth=10, top_k=5):
    print(result.rank, result.title, result.original)
~~~

Choose bm25, dense or hybrid. Pass device="cpu" at build and load or use --device cpu. Default device prefers CUDA. The loaded engine shares one index and lazily loads models. All paths retain the full paper text. Lexical scoring uses unique lower-case ASCII alphanumeric terms, k1 1.2 and b 0.75. Zero scores fill the tail by string ID, so a returned paper need not match a term. Dense retrieval uses a normalised mean over non-padding states, 256 tokens including special tokens, 384 dimensions and exact FP32 dot products. Both sources break ties by ascending string ID.

Source depth limits each list. Candidate depth trims the fused union or single list. Reranking stably sorts a prefix by descending logit, retaining the tail. With rerank=True the prefix defaults to the pool. Only the final top_k is returned. Original is the position before reranking. Missing source ranks and unscored logits are null. The cross-encoder truncates the paper within 512 tokens and rejects queries over 507 WordPieces. Queries may be arbitrary text. No judgements enter search.

## Optional local HTTP interface

~~~sh
python -m pip install -r information_retrieval/hybrid_search_engine/requirements-api.txt
python -m uvicorn information_retrieval.hybrid_search_engine.api:app --host 127.0.0.1
curl "http://127.0.0.1:8000/search?query=sleep%20and%20memory&rerank_depth=10"
~~~

Use /docs for parameters. Set SEARCH_INDEX to override indexes/scifact. A lock serialises model use. This teaching server has no authentication or public traffic controls.

## Reproduce the experiment

Read [the frozen protocol](PROTOCOL.md). Run on an idle machine with OMP_NUM_THREADS=4 and OPENBLAS_NUM_THREADS=1. The benchmark replaces local fixtures. Keep a clean checkout for comparison. Set INDEX07 to the absolute index path for live notebook inference and the CPU integration test. Otherwise the notebook runs title search and fixture replay without weights.

~~~sh
python -c "import shutil; shutil.copyfile('indexes/scifact/indexing.json','information_retrieval/hybrid_search_engine/results/indexing.json')"
python -m information_retrieval.hybrid_search_engine.benchmark indexes/scifact
python -m information_retrieval.hybrid_search_engine.report
python -m unittest information_retrieval.hybrid_search_engine.test_engine
python information_retrieval/hybrid_search_engine/make_notebook.py
python tools/verify_notebooks.py
~~~

## Website data contract

All files are in [results](results/). Preserve full precision in calculation. Join using string keys from [SciFact v1](../scifact/v1/). Static replay covers only the 300 claims.

- queries_00 through queries_11 each hold 25 claims in ascending string ID order. Arrays a, b and h contain 100 paper IDs in BM25, MiniLM and fused order. Positions start at one. Recompute each contribution as 1/(60+position), zero if absent. Sum and sort descending, then by string ID. Each scores entry holds fresh logits aligned with the corresponding prefix of h. Use [report.py](report.py) to replay. A larger prefix may change batch padding.
- summary contains macro metrics, claim coverage counts, paired 95% percentile intervals against hybrid and any changed positions relative to prior lessons. cases lists depth-100 outcomes by claim. failures gives judged titles, lexical score, full source ranks, union position before trimming (null if absent) and full-corpus fusion rank.
- performance records first calls in order (models shared), warm samples in execution order, component and total [median,P95] milliseconds, software and hardware, RSS snapshot and peak Torch GPU allocation in bytes. First calls exclude interpreter startup. Indexing records file bytes and stage seconds including writes, excluding download, parsing and final hashing. Shared storage excludes model caches. All configurations load both indexes. No isolated per-method memory claim.
- pareto contains ordered frontier keys and best feasible keys per budget in milliseconds. Null means no feasible method. checksums contains SHA-256 for every other JSON file.

[01.02 encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) · [01.06 reranker](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) · [SciFact via BEIR, attribution and CC BY-SA 4.0](../scifact/). The extracts join claims and titles to measured ranks. Retain data attribution and share-alike terms. Code is MIT.

## Which configuration would I ship?

For a local prototype with a 25 ms warm P95 target I would start with RRF. Its 23.94 ms leaves little margin. Validate under concurrent traffic before offering a service guarantee. At 100 ms P95 the ten-paper prefix has the highest observed NDCG and hit rate among feasible systems. It buys two net top-five successes over fusion across 300 claims. Its paired 95% hit-rate difference interval spans −0.0233 to +0.0367. New queries could reverse this choice.

| Method | NDCG@10 | MRR@10 | Recall@100 | Hits@5 | Median ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | .66046 | .62697 | .88589 | 224 | 6.78 | 8.80 |
| Dense | .64508 | .60472 | .92500 | 226 | 13.11 | 16.66 |
| RRF | .68261 | .64598 | .95433 | 233 | 20.21 | 23.94 |
| Prefix 10 | .68823 | .65864 | .95433 | 235 | 57.15 | 63.76 |
| Prefix 20 | .69168 | .66153 | .95433 | 228 | 95.45 | 102.83 |
| Prefix 50 | .69438 | .66149 | .95433 | 229 | 206.65 | 217.02 |
| Prefix 100 | .68942 | .65811 | .95433 | 229 | 386.97 | 399.19 |

Fifty maximised observed NDCG, but its paired difference interval versus fusion spans −.01729 to +.04043. These marginal intervals are exploratory. The test claims informed earlier lessons. Two passes over 30 claims give limited tail precision. Same-machine Windows measurements include CPU search and CUDA inference on an RTX 5060 Laptop GPU.

At depth 100 there were 57 NDCG improvements, 188 ties and 55 losses, with 13 top-five rescues and 17 drops. For “The one-child policy has been successful in lowering population growth.” the judged paper *Perinatal mortality in rural China: retrospective cohort study.* fell from third to 23rd. Judged evidence need not agree with a claim.

Eight of 13 missed claims lacked a judged candidate in either source. Five lost one at the fusion cut, at union positions 106, 129, 128, 154 and 129. All 13 lexical scores were positive. To isolate trimming, call fuse([a,b],depth=100,limit=154) on the saved source lists. The live API limits the pool to source depth to guarantee enough unique papers. Raising both depths changes the experiment.

**Numerical audit.** All historical top-100 lists matched except dense positions 73–74 for claim 587. In new order, papers 42662816 and 7581911 both scored 0.3954836130142212, invoking string-ID order. Scoring the same CUDA query against the earlier CPU document matrix gave 0.3954836130142212 and 0.3954836428165436. This one-step FP32 difference can reverse the order. Neither paper is judged for that claim. No fused or reranked positions changed. Aggregate checks against pytrec_eval agreed within 1e-12.
