"""Separate excess on overlapping components from disconnected false regions."""
from pathlib import Path
import csv
import json

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

if __package__:
    from .localization_cases import OUT, NAMES, validation
    from .localization_score import consensus
else:
    from localization_cases import OUT, NAMES, validation
    from localization_score import consensus


def error_parts(truth, pred, kidney):
    labels,n = ndi.label(pred,np.ones((3,3)))
    hits = np.unique(labels[truth & pred])
    attached = np.isin(labels,hits)
    excess = pred & ~truth
    tp = int((truth & pred).sum())
    total = int(pred.sum()+truth.sum())
    result = ("empty" if not pred.any() else "miss" if not tp else
              "partial" if 2*tp/total < .5 else "overlap")
    return dict(outcome=result, truth=int(truth.sum()), predicted=int(pred.sum()),
                dice=2*tp/total if total else None, false_regions=n-len(hits),
                attached_fp=int((excess & attached).sum()),
                detached_fp=int((excess & ~attached).sum()),
                outside_fp=int((excess & ~kidney).sum()) if kidney.any() else None,
                reference_inside=int((truth & kidney).sum()) if kidney.any() else None,
                predicted_inside=int((pred & kidney).sum()) if kidney.any() else None,
                retained_hit=bool((pred & truth & kidney).any()) if kidney.any() else None,
                kidney_pixels=int(kidney.sum()))


def main():
    rows = []
    for case, _, y, a, b in validation():
        k = NAMES.index(case["category"])
        if not k:
            continue
        stem = Path(case["image"]).stem
        with Image.open(OUT/"kidney_proxy"/(stem+".png")) as mask:
            proxy = np.asarray(mask)>0
        arms = {"E0":a}
        if k==2:
            arms["A"] = b
            with np.load(OUT/"predictions"/(stem+".npz")) as z:
                arms["StableA"] = consensus(z["rescue"],z["mirror"]) if "rescue" in z else a
        for arm,p in arms.items():
            row = error_parts(y==k,p==k,proxy)
            resized = Image.fromarray(y).resize(
                tuple(max(1,round(x*512/max(y.shape))) for x in y.shape[::-1]),Image.Resampling.NEAREST)
            row.update(image=stem,category=NAMES[k],group=case["group"],arm=arm,
                       resized_pixels=int((np.asarray(resized)==k).sum()),
                       route=case["label"])
            rows.append(row)
    with (OUT/"errors.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    stats = {}
    for category,arm in sorted({(r["category"],r["arm"]) for r in rows}):
        subset = [r for r in rows if r["category"]==category and r["arm"]==arm]
        known = [r for r in subset if r["kidney_pixels"]]
        stats[category+"_"+arm] = dict(
            outcomes={k:sum(r["outcome"]==k for r in subset) for k in ("empty","miss","partial","overlap")},
            available=len(known), ref_outside=sum(not r["reference_inside"] for r in known),
            before_hits=sum(r["dice"]>0 for r in known),
            gated_hits=sum(r["retained_hit"] for r in known),
            misses_inside=sum(r["outcome"]=="miss" and r["predicted_inside"]>0 for r in known),
            misses_outside=sum(r["outcome"]=="miss" and r["predicted_inside"]==0 for r in known),
            lost=sum(not r["resized_pixels"] for r in subset),
            outside_fp=sum(r["outside_fp"] for r in known),
            attached_fp=sum(r["attached_fp"] for r in subset),
            detached_fp=sum(r["detached_fp"] for r in subset))
    (OUT/"errors.json").write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=="__main__":
    main()
