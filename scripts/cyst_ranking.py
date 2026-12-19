"""One-to-one box matching, empirical false-positive curves and failure attribution."""
from collections import Counter
import numpy as np


def match(items,truth,threshold):
    remaining = set(range(len(truth)))
    result = []
    for box,score in items:
        l,t,r,b = box
        def iou(i):
            x,y,u,v = truth[i]
            area = max(0,min(r,u)-max(x,l))*max(0,min(b,v)-max(y,t))
            return area/((r-l)*(b-t)+(u-x)*(v-y)-area)
        idx = max(sorted(remaining),key=iou,default=None)
        val = iou(idx) if idx is not None else 0.
        hit = val>=threshold
        if hit:
            remaining.remove(idx)
        result.append((score,hit,val))
    return result


def failures(r,key):
    arm = r[key]
    if arm["coverage"]<.1:
        return "no_candidate"
    if match(arm["top"][:1],r["boxes"],.1)[0][2]<.1:
        return "ranking"
    if match(arm["top"][:1],r["boxes"],.1)[0][2]<.5:
        return "box"
    if arm["single"]["dice"]<.5:
        return "mask"
    return "success"


def metrics(rows,key,t):
    pairs = [match(r[key]["top"],r["boxes"],t) for r in rows]
    n = len(rows)
    total = sum(len(r["boxes"]) for r in rows)
    out = {}
    for k in (1,3,5):
        hits = sum(hit for p in pairs for _,hit,_ in p[:k])
        count = sum(len(p[:k]) for p in pairs)
        out[str(k)] = dict(hits=hits,recall=hits/total,precision=hits/count if count else 0,
                           false_per_image=(count-hits)/n)
    out["mrr5"] = float(np.mean([next((1/i for i,(_,hit,_) in enumerate(p,1) if hit),0.)
                                 for p,r in zip(pairs,rows) if r["boxes"]]))
    out["mean_top_iou"] = float(np.mean([p[0][2] if p else 0 for p,r in zip(pairs,rows) if r["boxes"]]))
    # Empirical FROC on held-out scores. Do not split equal scores or select an operating threshold.
    scores = Counter()
    positives = Counter()
    for p in pairs:
        for s,hit,_ in p:
            scores[s]+=1
            positives[s]+=hit
    fp = tp = 0
    budgets = {.25:0,.5:0,1.:0,2.:0}
    for s in sorted(scores,reverse=True):
        fp += scores[s]-positives[s]
        tp += positives[s]
        for budget in budgets:
            if fp<=budget*n:
                budgets[budget]=tp/total
    out["budget_recall"] = budgets
    return out
