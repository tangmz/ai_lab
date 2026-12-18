"""Query-level diagnostics. All scores use the Tutorial 01.03 evaluator."""
from collections import Counter
from statistics import fmean, median
import re

from ..retrieval_evaluation.evaluate import tokens
from ..retrieval_evaluation.metrics import bootstrap, macro

PRIMARY = "ndcg@10"
TOL = 1e-12
KEYS = [f"precision@{k}" for k in (1, 3, 5, 10)] + [
    f"recall@{k}" for k in (1, 3, 5, 10, 100)] + ["hit@10", "rr@10", "ap@100", PRIMARY]


def paired(rows, left, right):
    bounds = bootstrap(rows[left], rows[right])
    result = {}
    for key in KEYS:
        x, y = ([r[key] for r in rows[s].values()] for s in (left, right))
        diff = fmean(x)-fmean(y)
        result[key] = dict(delta=diff, relative=diff/fmean(y) if fmean(y) else None,
                           interval=bounds[key])
    return result


def features(text, relevant, terms, df, lengths, qlen):
    words = set(tokens(text))
    overlap = max(len(words & terms[d]) / len(words) for d in relevant)
    long = sum(lengths[d] > 256 for d in relevant)
    # Observable surface forms only. No entity recognition or clinical annotation.
    identifiers = {w for w in words if any(c.isdigit() for c in w) and any(c.isalpha() for c in w)}
    flags = dict(exact_identifier=any(identifiers & terms[d] for d in relevant),
                 rare=any(0 < df[w] <= 5 for w in words),
                 abbreviation=bool(re.search(r"\b[A-Z]{2,8}\b", text)),
                 identifier=bool(re.search(r"\b(?=\w*[A-Za-z])(?=\w*\d)\w+\b", text)),
                 number=bool(re.search(r"\d", text)),
                 negation=bool(words & {"no", "not", "never", "without", "neither", "nor"}),
                 low_overlap=overlap < .5, long_query=qlen > 24,
                 any_long=bool(long), all_long=long == len(relevant),
                 mixed=0 < long < len(relevant), all_short=not long)
    return dict(groups=[name for name, yes in flags.items() if yes],
                overlap=overlap, tokens=qlen, relevant_lengths={d: lengths[d] for d in relevant})


def analyse(docs, qs, labels, lengths, qlengths, ranks, rows):
    terms = {d: set(tokens(t)) for d, t in docs.items()}
    df = Counter(w for doc in terms.values() for w in doc)
    per = {}
    counts = Counter()
    for q, text in qs.items():
        a, b = (rows[s][q] for s in "AB")
        diff = b[PRIMARY]-a[PRIMARY]
        winner = "tie" if abs(diff) <= TOL else ("B" if diff > 0 else "A")
        category = ("both" if b["hit@10"] else "A_only") if a["hit@10"] else (
            "B_only" if b["hit@10"] else "neither")
        counts[winner] += 1
        counts[category] += 1
        info = features(text, labels[q], terms, df, lengths, qlengths[q])
        left, right = (set(ranks[s][q][:10]) for s in "AB")
        joined = left | right
        info.update(winner=winner, outcome=category, common=len(left & right),
                    jaccard=len(left & right)/len(joined), oracle=max(a[PRIMARY], b[PRIMARY]),
                    union={str(k): len((set(ranks["A"][q][:k]) | set(ranks["B"][q][:k]))
                                      & labels[q].keys())/len(labels[q]) for k in (10, 100)},
                    hits={s: {d: i for i, d in enumerate(ranks[s][q], 1) if d in labels[q]}
                          for s in rows},
                    metrics={s: [rows[s][q][key] for key in KEYS] for s in rows})
        per[q] = info
    groups = {}
    for group in ("exact_identifier", "rare", "abbreviation", "identifier", "number", "negation", "low_overlap",
                  "long_query", "any_long", "all_long", "mixed", "all_short"):
        for yes in (True, False):
            ids = [q for q in qs if (group in per[q]["groups"]) == yes]
            if ids:
                groups[group if yes else "other_"+group] = dict(n=len(ids), **{
                    s: fmean(rows[s][q][PRIMARY] for q in ids) for s in rows})
    cases = {}
    for category in ("A_only", "B_only", "both", "neither"):
        ids = [q for q in per if per[q]["outcome"] == category]
        if not ids:
            continue
        # Closest to within-category median signed difference, then lexical ID.
        def delta(q):
            return rows["B"][q][PRIMARY]-rows["A"][q][PRIMARY]
        centre = median(map(delta, ids))
        q = min(ids, key=lambda i: (abs(delta(i)-centre), i))
        cases[category] = dict(query_id=q, median_delta=centre, relevant=list(labels[q]),
                               top10={s: ranks[s][q][:10] for s in "AB"}, **per[q])
    comp = dict(counts=dict(counts), tolerance=TOL,
                **{key: fmean(v[key] for v in per.values()) for key in ("common","jaccard","oracle")},
                union={k: fmean(v["union"][k] for v in per.values()) for k in ("10","100")})
    return per, groups, cases, comp
