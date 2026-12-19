"""Paired ablations on the fixed cohort. Joint absence is skipped separately for each model."""
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi

if __package__:
    from .localization_cases import ROOT, OUT, NAMES, validation, read
else:
    from localization_cases import ROOT, OUT, NAMES, validation, read


def consensus(a,b):
    """Keep native components with support in the reversed horizontal view."""
    cc,_ = ndi.label(a>0,np.ones((3,3)))
    keep = np.unique(cc[(b>0)&(cc>0)])
    return np.where(np.isin(cc,keep),a,0)


def predictions(row):
    stem = Path(row["image"]).stem
    with np.load(OUT/"predictions"/(stem+".npz")) as z:
        a,t = z["old"],float(z["t0"])
        yield "E0",a,t
        for name in ("Cyst","Stone"):
            if row["label"]==name:
                yield name+"768",z["large"],float(z["ms"])
            else:
                yield name+"768",a,t
        if "rescue" in z:
            b,mirror = z["rescue"],z["mirror"]
            extra = float(z["t1"])
            yield "EmptyA",b,t+extra
            start = perf_counter()
            stable = consensus(b,mirror)
            yield "StableA",stable,t+extra+float(z["t2"])+1000*(perf_counter()-start)
        else:
            yield "EmptyA",a,t
            yield "StableA",a,t
        if row["label"]=="Cyst":
            with np.load(OUT/"filter"/(stem+".npz")) as f:
                yield "CystTrees",f["mask"],t+float(f["ms"])
        else:
            yield "CystTrees",a,t


def counts(y,p):
    tp = int((y&p).sum())
    n,m = int(y.sum()),int(p.sum())
    labels,total = ndi.label(p,np.ones((3,3)))
    return dict(dice=2*tp/(n+m) if n+m else None,iou=tp/(n+m-tp) if n+m else None,
                tp=tp,fp=m-tp,truth=n,false_components=total-len(np.unique(labels[p&y])))


def average(rows,metric):
    values = [r[metric] for r in rows if r[metric] is not None]
    return float(np.mean(values)) if values else None


def summarize(rows):
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    hits = sum(r["tp"]>0 for r in rows)
    positives = sum(r["truth"]>0 for r in rows)
    return dict(dice=average(rows,"dice"),iou=average(rows,"iou"),precision=tp/(tp+fp) if tp+fp else None,
                detections=hits,sensitivity=hits/positives,fp=fp,
                false_components=sum(r["false_components"] for r in rows))


def bootstrap(rows):
    groups = sorted({r["group"] for r in rows})
    index = {g:i for i,g in enumerate(groups)}
    draws = np.random.default_rng(42).multinomial(len(groups),np.full(len(groups),1/len(groups)),10000)
    def means(field):
        blocks = np.zeros((len(groups),3,2))
        for r in rows:
            if r[field] is not None:
                blocks[index[r["group"]],NAMES.index(r["channel"])-1] += [r[field],1]
        sums = (draws@blocks.reshape(len(groups),6)).reshape(-1,3,2)
        return np.divide(sums[:,:,0],sums[:,:,1],out=np.full((len(draws),3),np.nan),where=sums[:,:,1]>0)
    delta = means("dice")-means("baseline")
    return {name:np.nanquantile(values,[.025,.975]).tolist() for name,values in
            zip((*NAMES[1:],"mean"),(*delta.T,delta.mean(axis=1)))}


def main():
    data = {}
    for row,_,y,old,_ in validation():
        base = {}
        for arm,mask,ms in predictions(row):
            if mask.shape!=y.shape or (arm=="E0" and not np.array_equal(mask,old)):
                raise ValueError(row["image"])
            for k,channel in enumerate(NAMES[1:],1):
                scores = counts(y==k,mask==k)
                if arm=="E0":
                    base[k]=scores["dice"]
                data.setdefault(arm,[]).append(dict(arm=arm,image=row["image"],group=row["group"],
                    category=row["category"],channel=channel,ms=ms,baseline=base[k],
                    delta=(scores["dice"] or 0)-(base[k] or 0),**scores))
    report = {}
    for arm,rows in data.items():
        per = {name:summarize([r for r in rows if r["channel"]==name]) for name in NAMES[1:]}
        model = dict(classes=per,ci=bootstrap(rows),
                     small=average([r for r in rows if r["channel"]=="Stone" and 0<r["truth"]<20],"dice"),
                     normal_fp=sum(r["fp"] for r in rows if r["category"]=="Normal"),
                     improved=sum(r["delta"]>0 for r in rows),worse=sum(r["delta"]<0 for r in rows),
                     mean_ms=average(rows,"ms"),median_ms=float(np.median([r["ms"] for r in rows])))
        model.update({k:average(per.values(),k) for k in ("dice","iou")})
        report[arm]=model
        print(arm,model["dice"],model["iou"],model["ci"]["mean"],model["improved"],model["worse"])
    ref = read(ROOT/"outputs/gpu/colab/validation.json")["E0"]
    for name,stats in report["E0"]["classes"].items():
        for k in ("dice","iou","sensitivity","false_components"):
            if abs(stats[k]-ref["per_class"][name][k])>1e-8:
                raise ValueError((name,k))
    (OUT/"comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    with (OUT/"paired.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=data["E0"][0].keys())
        writer.writeheader()
        for rows in data.values():
            writer.writerows(rows)


if __name__=="__main__":
    main()
