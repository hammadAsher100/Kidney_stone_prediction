"""Training-only group diagnostics, conditional and classifier-routed scores."""
from collections import Counter
import csv
import json
import numpy as np
from cyst_ranking import failures,metrics,match
from localization_cases import ROOT,read,check
from localization_score import summarize

OUT = ROOT/"outputs/cyst_search"


def paired(rows,fn):
    groups = sorted({r["group"] for r in rows})
    totals = np.zeros((len(groups),2))
    for r in rows:
        totals[groups.index(r["group"])] += [fn(r),1]
    draws = np.random.default_rng(42).multinomial(len(groups),np.full(len(groups),1/len(groups)),10000)
    delta,n = (draws@totals).T
    return dict(groups=len(groups),up=int(sum(totals[:,0]>0)),down=int(sum(totals[:,0]<0)),
                ci=np.quantile(delta/n,[.025,.975]).tolist())


def hit(r,k):
    return int(any(v[1] for v in match(r[k]["top"][:1],r["boxes"],.1)))


def compare(rows):
    result = dict(n=len(rows),E0=summarize([r["E0"] for r in rows]))
    for k in ("heat","ext"):
        result[k] = dict(failure=Counter(failures(r,k) for r in rows),
                         all_half=sum(r[k]["coverage"]>=.5 for r in rows),
                         loose=metrics(rows,k,.1),strict=metrics(rows,k,.5),
                         single=summarize([r[k]["single"] for r in rows]),
                         union=summarize([r[k]["union"] for r in rows]))
    result["dice_vs_heat"] = paired(rows,lambda r:r["ext"]["single"]["dice"]-r["heat"]["single"]["dice"])
    result["dice_vs_E0"] = paired(rows,lambda r:r["ext"]["single"]["dice"]-r["E0"]["dice"])
    result["hit_change"] = paired(rows,lambda r:hit(r,"ext")-hit(r,"heat"))
    return result


def main():
    data = []
    for f in range(4):
        info = read(OUT/f"fold{f}.json")
        check(OUT/f"model{f}.joblib",info["sha256"])
        data.extend(info["cases"])
    cyst = [r for r in data if r["boxes"]]
    normal = [r for r in data if not r["boxes"]]
    if len(cyst)!=200 or len(normal)!=64 or len(set(r["name"] for r in data))!=264:
        raise ValueError("Wrong cohort")
    with (ROOT/"outputs/cyst_review/queue.csv").open() as stream:
        suspect = {r["image"] for r in csv.DictReader(stream) if "low_linked_overlap" in r["reasons"]}
    subsets = dict(all=cyst,unfamiliar=[r for r in cyst if r["correlation"]<.9],
                   transfer=[r for r in cyst if r["transfer"]],
                   uncertain=[r for r in cyst if r["name"] in suspect],
                   remaining=[r for r in cyst if r["name"] not in suspect])
    for key in ("fold","source"):
        for val in sorted({r[key] for r in cyst}):
            subsets[str(val)] = [r for r in cyst if r[key]==val]
    results = {k:compare(v) for k,v in subsets.items()}
    peaks = {r["name"]:r["peaks"] for r in read(OUT/"peaks.json")}
    def centered(box,truth):
        l,t,r,b = box
        return any(x<=(l+r)/2<u and y<=(t+b)/2<v for x,y,u,v in truth)
    results["center_check"] = {
        key:sum(any(centered(box,r["boxes"]) for box,_ in peaks[r["name"]][:k])
                for r in cyst if failures(r,"heat")=="no_candidate")
        for key,k in (("first",1),("any",None))}
    for name in subsets:
        r = results[name]
        print(name,r["n"],*[round(v["dice"],4) for v in [r["E0"],r["heat"]["single"],r["ext"]["single"]]],
              *[r[k]["loose"]["1"]["hits"] for k in ("heat","ext")])
    for key in ("heat","ext"):
        results[key+"_forced"] = {str(t):metrics(data,key,t) for t in (.1,.5)}
        results[key+"_normal"] = dict(forced=sum(r[key]["single"]["fp"] for r in normal),
            routed=sum(r[key]["single"]["fp"] for r in normal if r["route"]=="Cyst"),
            union=sum(r[key]["union"]["fp"] for r in normal if r["route"]=="Cyst"),
            proposals=sum(len(r[key]["top"]) for r in normal))
    controls = read(OUT/"controls.json")
    means = []
    for label in ("Tumor","Stone"):
        if len(controls[label])!=16 or any(r["route"]!=label for r in controls[label]):
            raise ValueError("Check routing of control cases")
        results[label] = summarize(controls[label])
        means.append(results[label]["dice"])
    times = {r["image"]:r["ms"] for r in controls["Cyst"]}
    results["E0_ms"] = float(np.mean(list(times.values())))
    for k in ("heat","ext"):
        results[k+"_ms"] = float(np.mean([r[k]["routed_ms"] for r in cyst if r["name"] in times]))
    for k in ("E0","heat","ext"):
        for option in (["single"] if k=="E0" else ["single","union"]):
            scored = [r["E0"] if k=="E0" or r["route"]!="Cyst" else r[k][option] for r in data]
            result = summarize(scored)
            result["mean_dice"] = (sum(means)+result["dice"])/3
            results[k+"_"+option] = result
    (OUT/"report.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
