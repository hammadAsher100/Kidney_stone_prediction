"""Paired comparisons on existing out-of-fold predictions only."""
import json
import numpy as np
from cyst_search_report import paired
from cyst_ranking import metrics
from localization_cases import ROOT,read
from localization_score import summarize

OUT = ROOT/"outputs/cyst_supervision"


def main():
    data = [r for f in range(4) for r in read(OUT/f"cases{f}.json")]
    cyst = [r for r in data if r["boxes"]]
    assert len(cyst)==200 and len({r["name"] for r in data})==264
    previous = read(ROOT/"outputs/cyst_search/report.json")
    other = sum(previous[k]["dice"] for k in ("Tumor","Stone"))
    results = {}
    def score(r,key):
        return r["E0"] if key=="E0" or r["route"]!="Cyst" else r[key]["single"]
    for key in ("E0","heat","ext","mixed","context","discordant","placebo"):
        record = summarize([score(r,key) for r in data])
        record.update(mean=(other+record["dice"])/3,normal=sum(score(r,key)["fp"] for r in data if not r["boxes"]))
        for subset,items in [("positive",cyst),("unfamiliar",[r for r in cyst if r["correlation"]<.9]),
                             ("transfer",[r for r in cyst if r["transfer"]])]:
            record[subset] = summarize([score(r,key) for r in items])
            for base in ("heat","E0","placebo","ext"):
                record[subset][base] = paired(items,lambda r:score(r,key)["dice"]-score(r,base)["dice"])
            if key!="E0":
                record[subset]["loose"] = metrics(items,key,.1)
                record[subset]["strict"] = metrics(items,key,.5)
        if key!="E0":
            record["forced"] = [metrics(data,key,t) for t in (.1,.5)]
        record["folds"] = [summarize([score(r,key) for r in cyst if r["fold"]==f])["dice"] for f in range(4)]
        results[key]=record
        print(key,*np.round([record["mean"],record["dice"],record["positive"]["dice"],
            record["unfamiliar"]["dice"],record["transfer"]["dice"],record["precision"]],5),
            record["detections"],record["fp"],record["false_components"],record["normal"])
        if key!="E0":
            for m in record["forced"]:
                print([m[str(k)]["hits"] for k in (1,3,5)],np.round(list(m["budget_recall"].values()),3))
    pairs = [r["contrast"] for r in cyst if "contrast" in r]
    results["paired_features"] = {k:np.median([[a[k],b[k]] for a,b in pairs],axis=0).tolist()
                                  for k in ("native","support","intensity","spread","area")}
    results["rank_wins"] = [sum(a["native"]*a["support"]**p>b["native"]*b["support"]**p
                                  for a,b in pairs) for p in (0,1)]
    print(len(pairs),results["paired_features"],results["rank_wins"])
    (OUT/"report.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
