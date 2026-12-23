# 01.06 · Fixed protocol

The primary comparison is mean NDCG@10 after jointly scoring all 100 standard RRF candidates minus the original ranking. Keep the original test split, k=60 and 100 inputs per source. No test-set tuning. Use cross-encoder/ms-marco-MiniLM-L6-v2 at 233902d25c440f23af6f7d6e94d2946bac0bee0a, raw logits and right truncation of only the title-plus-abstract after reserving the claim and special tokens at 512 positions. Break equal scores by original RRF rank.

For 5, 10, 20, 50 and 100, independently sort each prefix by the same saved scores and append the untouched tail. Compare both at five and ten. For depth five the original ranks 6–10 therefore still count at ten. Also compute a prefix oracle under that same constraint. Secondary metrics, subgroups, depths and individual cases are exploratory. Pair 10,000 bootstrap samples by query with seed 42 and report 95% percentile intervals. No new retrieval.

Time a separate warm pass for each depth on the same 30 claims sampled without replacement using seed 42 from lexically sorted IDs. Include tokenisation, pair inference, score transfer and sorting. Exclude catalogue loading and candidate generation. Report median and P95 wall time. Record the full scoring pass separately.
