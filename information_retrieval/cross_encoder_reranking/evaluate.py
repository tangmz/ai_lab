"""Reorder only each selected prefix. Never replace its candidate set."""
from pathlib import Path
from statistics import fmean
from collections import Counter
import math
from ..scifact.catalogue import verified, read, dump, DEPTHS
from ..retrieval_evaluation.metrics import measure, macro, bootstrap

OUT = Path(__file__).parent/"results"
PRIMARY = "ndcg@10"


def rerank(order, logits, depth):
    if not 0 < depth <= len(order) or len(set(order)) != len(order) or len(order) != len(logits):
        raise ValueError("Invalid candidate list")
    if not all(map(math.isfinite, logits)):
        raise ValueError("Non-finite logit")
    prefix = sorted(range(depth), key=lambda i:-logits[i])
    return [order[i] for i in prefix]+order[depth:]


def metrics(order, labels):
    row = {}
    for k in (5,10):
        m = measure(order, labels, k)
        for name in ("ndcg","precision","hit","rr","recall"):
            row[f"{name}@{k}"] = m[name]
    return row


def main():
    papers, claims, ranks = verified()
    scores = read(OUT/"logits.json")
    labels = {q:dict.fromkeys(c["relevant"],1) for q,c in claims.items()}
    base = {q:metrics(order,labels[q]) for q,order in ranks.items()}
    summary = {"baseline":macro(list(base.values())),"depths":{}}
    assert abs(summary["baseline"][PRIMARY]-.6826104962391715)<1e-12
    per = {q:dict(order=ranks[q], baseline=base[q], depths={}) for q in claims}
    for n in DEPTHS:
        rows, ceilings, recalls = {}, [], []
        counts = Counter()
        for q,rel in labels.items():
            order = ranks[q]
            new = rerank(order,scores[q],n)
            ideal = sorted(order[:n],key=lambda d:d not in rel)+order[n:]
            rows[q] = metrics(new,rel)
            oracle = metrics(ideal,rel)
            ceilings.append(oracle)
            delta = rows[q][PRIMARY]-base[q][PRIMARY]
            counts["tie" if abs(delta)<=1e-12 else "win" if delta>0 else "loss"]+=1
            old_hits, new_hits = (set(x[:5]) & rel.keys() for x in (order,new))
            counts["rescued"] += int(not old_hits and bool(new_hits))
            counts["dropped"] += int(bool(old_hits) and not new_hits)
            counts["gained_pairs"] += len(new_hits-old_hits)
            counts["lost_pairs"] += len(old_hits-new_hits)
            found = len(set(order[:n]) & rel.keys())
            recalls.append(found/len(rel))
            counts["claims"]+=int(found>0)
            counts["pairs"]+=found
            per[q]["depths"][n] = dict(metrics=rows[q],delta=delta,oracle=oracle[PRIMARY])
        mean = macro(list(rows.values()))
        summary["depths"][n] = dict(metrics=mean,oracle=macro(ceilings),
            candidate_recall=fmean(recalls),counts=dict(counts),
            delta=mean[PRIMARY]-summary["baseline"][PRIMARY],
            ci=bootstrap(rows,base,samples=10000,seed=42))
    cases = {}
    for q in claims:
        order = ranks[q]
        new = rerank(order,scores[q],100)
        rel = labels[q]
        a,b = [min((i for i,d in enumerate(x,1) if d in rel),default=101) for x in (order,new)]
        for key,yes in {"rescue":a>5 and b<=5,"loss":a<=5 and b>5,"absent":a==101,
                        "gain":b<a,"unchanged":a==b==1,"1280":q=="1280","1024":q=="1024"}.items():
            if yes and key not in cases:
                cases[key]=dict(query=q,claim=claims[q]["claim"],papers=[dict(id=d,title=papers[d]["title"],
                    before=order.index(d)+1 if d in order else None,after=new.index(d)+1 if d in new else None,
                    logit=scores[q][order.index(d)] if d in order else None,judged=d in rel)
                    for d in dict.fromkeys([*rel,order[0],new[0]])])
    dump(OUT/"summary.json",summary)
    dump(OUT/"cases.json",cases)
    for i in range(0,300,25):
        dump(OUT/f"queries_{i//25:02}.json",{q:per[q] for q in sorted(per)[i:i+25]})
    print(summary["depths"][100])


if __name__=="__main__":
    main()
