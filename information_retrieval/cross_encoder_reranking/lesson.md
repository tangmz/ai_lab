# Why retrieve 100 documents just to return five?
**01.06 · Cross-encoder reranking** · [Article](https://www.mingzetang.dev/lab/information-retrieval/cross-encoder-reranking) · [Previous lesson](https://www.mingzetang.dev/lab/information-retrieval/hybrid-search) · [Code and evidence](https://github.com/tangmz/ai_lab/tree/main/information_retrieval/cross_encoder_reranking)

CLAIM_EXAMPLE

Would you spend time reading 100 papers to choose five? First ask whether the paper you need is even among the candidates.

## 1 · Read a claim and a paper together

In [SciFact](https://aclanthology.org/2020.emnlp-main.609/) a query is a scientific claim. A judgement links it to a paper providing evidence, which can support or challenge the claim. We see only titles and abstracts. Unjudged papers score zero because their usefulness is unknown.

[Hybrid search](https://www.mingzetang.dev/lab/information-retrieval/hybrid-search) gave each paper one vote per list, $1/(60+r)$ at rank $r$. A cross-encoder instead reads a pair of texts in one transformer pass. Query tokens can attend directly to paper tokens. This costs a new pass for each pair, even if we have already seen the paper for a different claim.

Our [MS MARCO model](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) reads CLS, the claim, SEP, the title and abstract, then SEP. At most 512 positions fit. We preserve the whole claim and truncate the paper on the right. The classifier produces a raw score $z$ called a logit. The sigmoid $1/(1+e^{-z})$ preserves the order, so sorting logits avoids an unnecessary conversion. The scores are not calibrated probabilities that the claim is true.

Run all cells with NumPy and Matplotlib. The embedded extract stores the measured logits, judged positions, examples and wall times. To repeat inference, see the linked repository. No model download is needed here.
@@
import base64, json, zlib
import numpy as np
import matplotlib.pyplot as plt
e = json.loads(zlib.decompress(base64.b64decode(
PAYLOAD
)))
case = e["cases"]["rescue"]
print(case["claim"])
for p in case["papers"]:
    print(p["title"])
    print("Judged evidence" if p["judged"] else "Unjudged",
          "· original rank", p["before"], "· new rank",p["after"],"· score",p["logit"])
@@
## 2 · Freeze retrieval before testing ranking

We used 100 candidates from each retriever, then retained the first 100 unique results after standard fusion. Sorting the top $n$ means moving only those $n$ entries. Leave positions $n+1$ through 100 untouched. Ties preserve original order. A catalogue ID follows a paper across experiments. Its rank is simply its current one-based position.

The 339 positive claim–paper pairs become 330 in the union and 324 after fusion. Nine never entered either list and six fell below the fusion cut. A reranker cannot restore those fifteen. Several papers may inform one claim, so count claims separately.
@@
depths = [5,10,20,50,100]
rows = e["rows"]
def reorder(logits,n):
    return sorted(range(n), key=lambda i:-logits[i])+list(range(n,100))
def gain(order,positive,k):
    numerator = sum(1/np.log2(i+2) for i,d in enumerate(order[:k]) if d in positive)
    ideal = sum(1/np.log2(i+2) for i in range(min(k,len(positive))))
    return numerator/ideal

coverage = [sum(any(i<n for i in pos) for pos,z in rows) for n in depths]
print("Prefix sizes:",depths,"claims with evidence:",coverage)
assert coverage == [233,248,264,282,287]
@@
## 3 · What is achievable with each budget?

For one judged paper at rank six, the first five get no credit. At ten the score is $1/\log_2(7)=0.3562$. Moving it to rank two earns $1/\log_2(3)=0.6309$. With several positives, divide discounted gain by the ideal gain over all known positives. The embedded positions below start at zero for array indexing. A sentinel of 100 represents a missing positive and keeps the denominator correct.

An oracle puts all known positives in the prefix first. It cannot bring in a paper from outside that prefix. It uses the answer key and measures headroom. At depth five, changing the order cannot change which five papers are displayed.
@@
base = np.array([gain(range(100),pos,10) for pos,z in rows])
assert np.isclose(base.mean(), .6826104962391715)
means, ceilings, hits = [],[],[]
for n in depths:
    new = np.array([gain(reorder(z,n),pos,10) for pos,z in rows])
    ceiling = [gain(sorted(range(n),key=lambda i:i not in pos)+list(range(n,100)),pos,10)
               for pos,z in rows]
    means.append(new.mean())
    ceilings.append(np.mean(ceiling))
    hits.append(sum(bool(set(reorder(z,n)[:5]).intersection(pos)) for pos,z in rows))
    np.testing.assert_allclose(means[-1],e["summary"]["depths"][str(n)]["metrics"]["ndcg@10"])
    print(n,"NDCG@10",round(means[-1],5),"oracle",round(ceilings[-1],5),"hits at five",hits[-1])
assert hits[0] == 233
@@
Each point below uses exactly the same claims. The dashed reference is the unmodified RRF mean. Comparing every prefix at ten keeps the evaluation budget fixed, including the untouched tail for depth five.
@@
blue,rust = "#145b70","#ac4728"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
fig,ax=plt.subplots(figsize=(7,3.7),layout="constrained")
ax.plot(depths,means,"o-",color=blue,label="Cross-encoder")
ax.plot(depths,ceilings,"s:",color=rust,label="Prefix oracle")
ax.axhline(base.mean(),ls="--",color="#454545",label="Original RRF")
ax.set(xticks=depths,xlabel="Papers scored per claim",ylabel="Mean NDCG@10")
ax.legend(frameon=False)
plt.show()
@@
## 4 · Quantify changes within claims

The only primary comparison is the 100-paper reranker minus RRF on NDCG@10. Pair the two scores first. Draw 300 whole claims with replacement, 10,000 times. Resampling documents would incorrectly treat papers competing for a slot as independent. The interval assumes exchangeable claims. It omits missing labels, domain shift and future model changes.
@@
diff = new-base
ix = np.random.default_rng(42).integers(len(diff),size=(10000,len(diff)))
ci = np.quantile(diff[ix].mean(axis=1),[.025,.975])
np.testing.assert_allclose(ci,e["summary"]["depths"]["100"]["ci"]["ndcg@10"],atol=1e-12)
print("Mean change and paired 95% interval",diff.mean(),ci)
print("Better, tied, worse:",sum(diff>1e-12),sum(abs(diff)<=1e-12),sum(diff < -1e-12))
fig,ax=plt.subplots(figsize=(7,3),layout="constrained")
ax.hist(diff,bins=np.linspace(-1.025,1.025,42),color=blue)
ax.axvline(0,ls=":",color="black")
ax.set(xlabel="Change in NDCG@10 per claim",ylabel="Claims")
plt.show()
@@
INTERPRET

## 5 · Look at a loss and an unreachable answer

The next two claims illustrate different failures. A relevant paper can be present and lose a display slot, or it can be absent before scoring. In the latter case the model has no score for it. The first example calls for inspecting scores and visible text. The second calls for inspecting candidate generation.
@@
for key in ["loss","absent"]:
    item=e["cases"][key]
    print(item["claim"])
    for p in item["papers"]:
        status="judged" if p["judged"] else "unjudged"
        print(p["title"],"·",status,"·",p["before"],"→",p["after"])
@@
## 6 · What does a larger pool cost?

Quality comes from sorting prefixes of one saved score vector. Timing uses fresh inference for each depth on the same 30 claims with rotated execution order. Each request covers tokenisation, model execution, score transfer and sorting. Index lookup, first-stage retrieval, network costs and concurrent traffic are outside the measurement. Median and P95 describe this machine. P95 from only 30 claims is sensitive to individual requests.
@@
times=np.array([e["latency"][str(n)] for n in depths])
fig,ax=plt.subplots(figsize=(7,3.4),layout="constrained")
for i,label in enumerate(["Median","P95"]):
    ax.plot(depths,times[:,i],["o-","s--"][i],color=[blue,rust][i],label=label)
ax.set(xticks=depths,xlabel="Papers scored per claim",ylabel="Milliseconds")
ax.legend(frameon=False)
plt.show()
for n,t in zip(depths,times):
    print(n, "median and P95 (ms)", t.round(2))
@@
## Exercises and worked solutions

1. If you can afford only five pairs, how many additional claims can gain their **first** top-five hit? The answer is zero because a permutation preserves the set. Try a ten-paper prefix to see the first opportunity for rescue.
2. Count claims that still lack evidence after retrieving 100. Compare that number with the missing claim–paper pairs. Multiple positives explain why these counts differ.
3. How many additional top-five hits does the last doubling buy? Compare the extra median time with the value of a hit in your application. Choose a budget on fresh validation data before deployment.
@@
print("Claims without evidence at 100:",len(rows)-coverage[-1])
print("Missing pairs:",sum(i==100 for pos,z in rows for i in pos))
print("Net top-five gain from 50 to 100:",hits[-1]-hits[-2])
print("Extra median milliseconds:",times[-1,0]-times[-2,0])
