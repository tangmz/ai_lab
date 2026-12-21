# 01.05 · Evaluation plan

Before fusion, verify the 300 test queries against 01.04, including the positive ranks through 100. Freeze A as full BM25 and B as native MiniLM. Primary C uses equal contributions, k=60, 100 candidates per list and 100 outputs. Compare C−A and C−B on NDCG@10 with 10,000 paired resamples (seed 42), 95% marginal and 97.5% Bonferroni intervals. All other measures, weight, depth and constant sweeps are exploratory.
