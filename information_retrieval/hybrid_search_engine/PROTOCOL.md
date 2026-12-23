# 01.07 · Decision protocol

Freeze before indexing. On the same 300 SciFact claims compare BM25, normalised MiniLM, RRF (60, two lists of 100, retain 100) and stable logit sorting of its first 10, 20, 50 or 100 papers. Preserve the tail. Use 01.03 binary judgements, macro NDCG and MRR at ten, recall at 100 and hit at five. Audit ranks against 01.05 and 01.06 separately. Earlier results are known. No independent test or tuning claim.

Time one serial local call returning 100 typed results. Include tokenisation, inference, CPU ranking and assembly. Exclude network, disk setup and judgement lookup. FP32, one query, batches of 16 pairs, blocking host transfers. Record first use separately, warm each path three times, then time two passes over the same 30 claims sampled without replacement (NumPy seed 42), rotating method order. Run all 300 separately for quality. No query or logit cache. Record model and index costs separately. Shared resident engine, warm file cache possible. GPU for transformers when available, CPU for lexical and vector search.

For median and P95 separately maximise NDCG or hit within 25/50/100/200/500 ms, breaking ties by latency. Report non-dominated points. Compare each with RRF by 10,000 paired claim resamples (seed 42), descriptive percentile intervals only. No family-wise inference. Inspect every RRF miss at 100 against full rankings.
