# Does combining keyword and semantic search improve retrieval?
**01.05 · Hybrid search with Reciprocal Rank Fusion (RRF)**

[Previous experiment](https://www.mingzetang.dev/lab/information-retrieval/retrieval-benchmark) · [Reproduction guide](https://github.com/tangmz/ai_lab/tree/main/information_retrieval/hybrid_search)

A catalogue gives you two lists. The first puts a venue called X first. The second puts Z first. Both put Y second. Would you put Y above both winners? Decide before running the example. Then ask what happens if X is the only relevant venue.

In [01.04](https://github.com/tangmz/ai_lab/tree/main/information_retrieval/retrieval_benchmark), 27 claims had a top-ten hit from BM25 alone and 23 from MiniLM alone. Those are opportunities. A ranking still has to spend its ten slots.

## 1 · Why throw away the scores?

BM25 sums corpus-dependent term contributions. Cosine compares unit vectors and is bounded by −1 and 1. Multiplying every BM25 score by ten preserves its order but can change a raw sum with cosine. Rank fusion is invariant to strictly increasing transformations that preserve ties. The price is that a near tie and a decisive lead look identical if the positions are the same.

[Cormack, Clarke and Büttcher (2009)](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf) gave each list one vote per ranked item, decreasing with position. For a finite window $L$, write

$$S(d)=\sum_{j:d\in T_j(L)}\frac{1}{k+r_j(d)}.$$

Here $T_j(L)$ is the first $L$ items of list $j$ and ranks start at one. Missing documents contribute exactly zero. In our primary run $k=60$ smooths position differences, $L=100$ controls evidence admitted per list, the final output count is 100 and the main evaluation cutoff is ten. The cutoff does not change the fused order.

In the example $S(X)=1/61$, $S(Z)=1/61$ and $S(Y)=2/62$. Since $2/62>1/61$, Y wins. A document appearing at rank $r$ in both lists beats a solitary first place when $2/(k+r)>1/(k+1)$, or $r<k+2$. At 60 even two appearances at 61 can beat a solitary winner.

## 2 · Implement the vote

Keep each source contribution so that an engineer can explain the order. Reject duplicates before truncating. Sort equal scores by string ID. Weighting is an extension. A zero weight removes the source completely.
@@
RRF_SOURCE
@@
Try the two lists before changing either rank. Each bar shows the arithmetic behind the order.
@@
import numpy as np
import matplotlib.pyplot as plt
import json, base64, zlib
from collections import Counter

plt.rcParams.update({"figure.dpi":115,"font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.titlelocation":"left"})
blue, rust, ink = "#126276", "#ac4828", "#243544"
example = [["X","Y"],["Z","Y"]]
result = fuse(example)
print(result)
fig, ax = plt.subplots(figsize=(7,2.6),layout="constrained")
parts = np.array([row[2] for row in result])
names = [row[0] for row in result]
ax.barh(names,parts[:,0],color=blue,label="List 1")
ax.barh(names,parts[:,1],left=parts[:,0],color=rust,hatch="//",label="List 2")
ax.set(xlabel="Sum of reciprocal contributions",title="Two second places beat one first place")
ax.invert_yaxis()
ax.legend(frameon=False,loc="lower right")
plt.show()
@@
If only X is relevant, list one has NDCG@1 of 1. Fusion puts Y first and earns 0. Agreement also rewards shared mistakes. Two retrievers trained on similar data or relying on similar features may repeat the same error.

### Why the constant matters

Relative to position $r>1$, first place receives $(k+r)/(k+1)=1+(r-1)/(k+1)$ times the credit. The second term shrinks towards zero with increasing $k$. At $k=1$ the first vote is 5.5 times the tenth. At 60 it is just $70/61$ times the tenth. A large constant makes membership in both windows increasingly important.
@@
ranks = np.arange(1,101)
fig,ax=plt.subplots(figsize=(7,3.2),layout="constrained")
for k,style in [(1,"-"),(10,"--"),(60,"-."),(200,":")]:
    ax.plot(ranks,(k+1)/(k+ranks),style,label=f"k = {k}")
ax.set(xlabel="One-based position",ylabel="Fraction of first-place credit",
       title="How quickly does a vote lose weight?")
ax.legend(frameon=False)
plt.show()
@@
## 3 · Establish the same starting line

We used full-document BM25 and native 256-token MiniLM from 01.04. Both searched the same 5,183 papers and 300 [BEIR](https://arxiv.org/abs/2104.08663) [SciFact](https://aclanthology.org/2020.emnlp-main.609/) queries. The runner rebuilds both lists through rank 500 and checks all thirteen baseline metrics and all judged ranks through 100 before fusion. Hit positions alone cannot tell us whether two unjudged papers are the same document.

The compressed JSON below is the measured extract for offline execution. It contains the complete top hundreds as well as the deeper sweep results. Regenerate the depth-500 lists using the repository instructions. All qrels are positive. An unjudged paper consumes a slot without earning credit. That convention can penalise a genuinely useful result.
@@
data = json.loads(zlib.decompress(base64.b64decode(
PAYLOAD
)))
queries = data["queries"]
ids = sorted(queries)
def ndcg(order, relevant, cutoff=10):
    ideal = sum(1/np.log2(i+2) for i in range(min(cutoff,len(relevant))))
    return sum(1/np.log2(i+2) for i,d in enumerate(order[:cutoff]) if d in relevant)/ideal

def evaluate_query(row, k=60, depth=100):
    assert depth <= 100, "For deeper runs use the full candidate archive"
    a,b = row["A"], row["B"]
    c = [d for d,_,_ in fuse([a,b],k=k,depth=depth)]
    return [ndcg(order,row["rel"]) for order in (a,b,c)]

scores = np.array([evaluate_query(queries[q]) for q in ids])
summary = data["summary"]["systems"]
np.testing.assert_allclose(scores.mean(0),[summary[s]["ndcg@10"] for s in "ABC"], atol=1e-12)
print("A, B, C:",scores.mean(0))
@@
## 4 · Does a reader see better results?

NDCG discounts later positives by $1/\log_2(1+r)$ and divides by the best achievable gain for that claim. Recall@100 asks whether the candidates contain the evidence. They answer different questions. AP@100 divides by every known positive, including those missed.
@@
metrics = ["precision@1","ndcg@10","rr@10","hit@10","recall@100","ap@100"]
fig,ax=plt.subplots(figsize=(7,3.6),layout="constrained")
for j,(label,marker,col) in enumerate(zip(["BM25","MiniLM","RRF"],"os^",[blue,rust,ink])):
    values = [summary["ABC"[j]][key] for key in metrics]
    print(label,np.round(values,5))
    ax.scatter(values,np.arange(len(metrics))+(j-1)*.18,marker=marker,label=label,color=col)
ax.set(yticks=range(len(metrics)),yticklabels=["P@1","NDCG@10","MRR@10","Hit@10","Recall@100","MAP@100"],
       xlabel="Mean across 300 claims",title="Which outcome changes with fusion?")
ax.legend(frameon=False,bbox_to_anchor=(1,1))
plt.show()
@@
## 5 · Look inside a failure

The following case IDs are selected by ascending string ID within each observed category. They illustrate rank arithmetic. A rank of None means outside the stored depth (500 for a retriever, 100 for fusion). A rank of 101 has zero weight in the standard experiment even if the original paper was retrieved.
@@
for key,case in data["cases"].items():
    print(key,case["query"],case["claim"])
    print("NDCG",np.round(case["ndcg"],4))
    for r in case["relevant"]+[case["leader"]]:
        print(r["id"],r["ranks"],r["parts"],"=",r["score"])
    print()
@@
Check the leader's two terms against the strongest relevant candidate. A positive retrieved by just one source can lose to papers appearing twice. A positive below rank ten in both sources may also enter the first ten. Fusion cannot recover a positive absent from both input windows.

Group queries by the original hit flags. Separately, low overlap means that even the closest judged paper contains fewer than half the distinct lexical query terms. That second grouping requires the answer key, so it cannot select a retriever for a new claim.
@@
groups=data["groups"]
keys=["A_only","B_only","both","neither"]
fig,ax=plt.subplots(figsize=(7,3),layout="constrained")
hits=np.array([groups[k]["hits"]["C"] for k in keys])
misses=np.array([groups[k]["n"] for k in keys])-hits
labels=["BM25 only","MiniLM only","Both","Neither"]
ax.barh(labels,hits,color=blue,label="Fusion hit")
ax.barh(labels,misses,left=hits,color=rust,hatch="//",label="Fusion miss")
ax.set(xlabel="Claims",title="Do the original successes survive in ten slots?")
ax.legend(frameon=False)
print(groups)
plt.show()
@@
## 6 · How much does the chosen window matter?

Hold depth at 100 while varying the constant. Then hold the constant at 60 while varying depth. More candidates can add a second vote for an existing candidate, changing its position even when every newly admitted document begins far down a list. At depth ten, at most 20 unique items can reach the output, regardless of the requested count.

The curves and grid below are exploratory test-set measurements. Choosing their maximum and reporting it as a fresh estimate would use the evaluation data twice.
@@
grid=data["grid"]
ks=sorted(map(int,grid["100"]))
depths=sorted(map(int,grid))
z=np.array([[grid[str(d)][str(k)]["ndcg@10"] for k in ks] for d in depths])
def curve(xs,ys,title,xlabel):
    fig,ax=plt.subplots(figsize=(7,3),layout="constrained")
    ax.plot(xs,ys,"o-",color=blue)
    ax.axhline(scores[:,0].mean(),color=rust,ls="--",label="BM25")
    ax.set(xlabel=xlabel,ylabel="Mean NDCG@10",title=title)
    ax.legend(frameon=False)
    print(list(zip(xs,np.round(ys,5).tolist())))
    plt.show()

curve(ks,z[depths.index(100)],"Can a rank-one result survive a second vote?","Rank constant k (depth 100)")
curve(depths,z[:,ks.index(60)],"Does admitting more candidates help?","Candidates per list (k = 60)")
@@
For each depth, compare the highest cell with the fixed $k=60$ cell. The rows describe only this grid and collection. A shallow window creates a sharp discontinuity at its boundary. Increasing the constant flattens weights inside the window while leaving the next document's contribution at zero.
@@
fig,ax=plt.subplots(figsize=(8,3.8),layout="constrained")
ax.imshow(z,cmap="Blues",aspect="auto",vmax=z.max()+np.ptp(z)*.45)
for (i,j),v in np.ndenumerate(z):
    ax.text(j,i,f"{v:.4f}",ha="center",va="center",weight="bold" if v==z[i].max() else "normal")
ax.set(xticks=range(len(ks)),xticklabels=ks,yticks=range(len(depths)),yticklabels=depths,
       xlabel="Rank constant",ylabel="Candidates per list",title="NDCG@10 · row maxima in bold")
plt.show()
for depth,row in zip(depths,z):
    print(depth,ks[row.argmax()],round(row.max(),6),data["coverage"][str(depth)])
@@
## 7 · What happens if one list counts more?

For lexical weight $w$ we multiply its vote by $w$ and the dense vote by $1-w$. Equal weights halve all canonical scores and preserve their order. The endpoints discard the zero-weight list. This is an extension of rank fusion. [Bruch, Gai and Ingber](https://arxiv.org/abs/2210.11934) also study combining retrieval **scores**, which retains information about score gaps. This experiment does not evaluate that alternative.
@@
weights=np.arange(11)/10
ys=[data["weights"][str(float(w))]["ndcg@10"] for w in weights]
np.testing.assert_allclose([ys[0],ys[5],ys[-1]],scores.mean(0)[[1,2,0]])
curve(weights,ys,"Which source benefits from extra weight?","BM25 weight (remainder to MiniLM)")
@@
## 8 · How much uncertainty surrounds the two comparisons?

For each baseline $s$, compute $d_i=C_i-s_i$ on the same claim. Draw 300 claim indices with replacement and average the selected differences. Repeat 10,000 times with seed 42. This keeps difficult queries paired. The ordinary interval takes the 2.5th and 97.5th percentiles. For two planned contrasts the Bonferroni interval takes the 1.25th and 98.75th percentiles. It targets approximate family-wise coverage under the bootstrap assumptions. It does not cover the parameter search.
@@
draws=np.random.default_rng(42).integers(len(ids),size=(10000,len(ids)))
fig,axes=plt.subplots(2,1,figsize=(7,4.5),sharex=True,layout="constrained")
for i,ax in enumerate(axes):
    diff=scores[:,2]-scores[:,i]
    sampled=diff[draws].mean(axis=1)
    interval=np.quantile(sampled,[.0125,.9875])
    ref=data["paired"]["comparisons"]["AB"[i]]
    np.testing.assert_allclose(interval,ref["adjusted"],atol=1e-12)
    print("AB"[i],diff.mean(),np.quantile(sampled,[.025,.975]),interval,ref["counts"]["ndcg@10"])
    ax.hist(diff,bins=np.linspace(-1.025,1.025,42),color=blue,edgecolor="white")
    ax.axvline(0,ls=":",color=ink)
    ax.set(ylabel="Claims",title="Fusion minus "+["BM25","MiniLM"][i])
axes[-1].set_xlabel("Change in NDCG@10")
plt.show()
@@
## 9 · What would justify a deployment?

INTERPRETATION

The intervals assume exchangeable queries. They cannot account for incomplete judgements, shared topics, changes in traffic or repeated model selection. RRF has to wait for the input lists. Parallel execution can overlap the two searches but a timeout can remove an entire vote. With $m$ sources of depth $L$ and $U$ unique documents, accumulating scalar totals costs $O(mL)$ and sorting costs $O(U\log U)$. Our explanation-friendly implementation also stores $m$ terms per candidate, costing $O(mU)$ space and initialisation. For [Elasticsearch](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion), check the engine's window and output-size constraints before copying the experiment.

### Exercises

1. Reduce the hand example to depth one. Which document disappears, and how does the tie break?
2. Count judged query–paper pairs available at depth 100 but absent from the fused ten. Compare with the pairs absent from both windows.
3. Suppose a perfect ranker knew the positive IDs in the union. How much room would remain above RRF? Does this number describe a deployable system?
@@
print("Depth one:",fuse(example,depth=1))
cov=data["coverage"]["100"]
print("Available but outside ten:",cov["pairs"]["left_out10"])
print("Unavailable:",cov["pairs"]["absent"])
print("Oracle minus RRF:",cov["means"]["oracle"]-scores[:,2].mean())
@@
Y vanishes and X precedes Z by string order. In the second exercise, only the available papers can move up without changing retrieval. The oracle puts those judged positives first and keeps the ideal denominator from the whole corpus. It uses the answer key. The remaining engineering question is whether a model reading the query and candidate together can close part of that gap within the latency budget.
