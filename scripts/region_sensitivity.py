"""Report similarity strata and dependence on high-impact validation groups without refitting."""
from collections import defaultdict
import json
from cyst_regions import OUT, ROOT, read, rows
from localization_score import bootstrap, summarize
from region_development import compare


def main():
    donors = {r["image"]:r for r in read(OUT/"retrieval.json")}
    cases = read(OUT/"cases.json")
    result = {}
    for name,selected in (("all",cases),("transfer",[c for c in cases if c["transfer"]])):
        for close in (False,True):
            subset = [c for c in selected if (donors[c["name"]]["correlation"]>=.90)==close]
            values = compare(subset,"candidate")
            values["retrieval"] = summarize([donors[c["name"]]["near"] for c in subset])
            result[f"{name}_close_{close}"] = values
            print(name,close,values["n"],values["groups"],values["delta95"],
                  [(round(values[k]["dice"],5),values[k]["detections"])
                   for k in ("E0","candidate","retrieval")])
    base = ROOT/"outputs/region_validation"
    records = [r for r in rows(base/"paired.csv") if r["arm"]=="Cyst"]
    groups = defaultdict(float)
    for r in records:
        for key in ("dice","baseline"):
            r[key] = float(r[key]) if r[key] else None
        groups[r["group"]] += float(r["delta"])
    ordered = sorted(groups,key=groups.get,reverse=True)
    for count in (1,3):
        keep = [r for r in records if r["group"] not in ordered[:count]]
        interval = bootstrap(keep)["mean"]
        result[f"without_best_{count}"] = interval
        print(count,interval,sum(groups[g] for g in ordered[:count])/sum(groups.values()))
    (base/"sensitivity.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
