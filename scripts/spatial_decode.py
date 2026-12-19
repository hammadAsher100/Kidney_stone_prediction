"""Fixed reflection-based component policies with a training-only gate."""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from scipy import ndimage as ndi

if __package__:
    from .localization_cases import ROOT,read
    from .localization_score import counts,summarize
else:
    from localization_cases import ROOT,read
    from localization_score import counts,summarize

OUT = ROOT/"outputs/spatial_study"


def decode(old,mirror,mode):
    if mode=="E0":
        return old
    ids,_ = ndi.label(old,np.ones((3,3)))
    supported = np.unique(ids[mirror & old])
    stable = np.isin(ids,supported)
    if mode=="strict":
        return stable
    if mode!="remote":
        raise ValueError(mode)
    if not len(supported):
        return old
    # Preserve whole nearby components within 1/8 of the short image dimension.
    near = ndi.distance_transform_edt(~stable) <= min(old.shape)/8
    return np.isin(ids,np.unique(ids[near & old]))


def guard(old, remote, support):
    """Veto removal for the entire component if any aligned view supports it."""
    ids,_ = ndi.label(old,np.ones((3,3)))
    keep = np.unique(ids[old & support])
    return remote | np.isin(ids,keep)


def interval(rows):
    blocks = defaultdict(lambda:np.zeros(6))
    for r in rows:
        blocks[r["group"]] += [r["dice"] or 0,r["dice"] is not None,r["baseline"] or 0,
                              r["baseline"] is not None,r["fp_change"],1]
    x = np.stack(list(blocks.values()))
    weights = np.random.default_rng(42).multinomial(len(x),np.full(len(x),1/len(x)),10000)
    a,n,b,m,fp,k = (weights@x).T
    return dict(groups=len(x),delta95=np.quantile(a/n-b/m,[.025,.975]).tolist(),
                fp_delta95=np.quantile(fp/k,[.025,.975]).tolist())


def passes(scores):
    e = scores["E0"]
    return [name for name in ("remote","strict") if
            scores[name]["detections"]==e["detections"] and scores[name]["dice"]>=e["dice"]
            and scores[name]["fp"]<e["fp"] and scores[name]["false_components"]<e["false_components"]
            and scores[name]["precision"]>=e["precision"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation",action="store_true")
    args = parser.parse_args()
    split = "val" if args.validation else "train"
    if args.validation:
        mode = read(OUT/"train.json")["selected"]
        if not mode:
            raise ValueError("No training candidate qualified")
        modes = ["E0",mode]
    else:
        modes = ["E0","remote","strict"]
    stats = defaultdict(lambda:defaultdict(list))
    sha = read(ROOT/"outputs/gpu/cuda_probe.json")["sha256"]["segmenter"]
    seen = set()
    for p in sorted((OUT/split).glob("*.npz")):
        with np.load(p) as d:
            y,a,b = d["truth"],d["old"],d["mirror"]
            name,part,g = (str(d[k]) for k in ("image","part","group"))
            if str(d["checkpoint"])!=sha or name in seen or (part=="val")!=args.validation:
                raise ValueError(p)
            seen.add(name)
        ref = counts(y,a)
        for mode in modes:
            r = counts(y,decode(a,b,mode))
            stats[part][mode].append(dict(image=name,group=g,part=part,mode=mode,
                baseline=ref["dice"],fp_change=r["fp"]-ref["fp"],**r))
    expected = {"val":20} if args.validation else {"original":108,"transfer":92}
    if {k:len(v["E0"]) for k,v in stats.items()}!=expected:
        raise ValueError("Incomplete input")
    if not args.validation:
        groups = [{r["group"] for r in stats[k]["E0"]} for k in expected]
        if groups[0]&groups[1]:
            raise ValueError("Group overlap")
    result = {}
    for part,variants in stats.items():
        result[part] = {mode:dict(**summarize(rows),**interval(rows)) for mode,rows in variants.items()}
    if not args.validation:
        result["selected"] = next((m for m in ("remote","strict")
                                   if all(m in passes(v) for v in result.values())),None)
    (OUT/(split+".json")).write_text(json.dumps(result,indent=2,allow_nan=False))
    with (OUT/(split+".csv")).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=next(iter(stats.values()))["E0"][0].keys())
        writer.writeheader()
        for variants in stats.values():
            for rows in variants.values():
                writer.writerows(rows)
    print(result)


if __name__=="__main__":
    main()
