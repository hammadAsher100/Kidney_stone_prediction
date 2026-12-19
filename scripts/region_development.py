"""Paired training-group estimates for held-out specialist predictions."""
import json
import numpy as np
from cyst_regions import ROOT, rows, grouped, read
from localization_score import summarize


def compare(cases,key):
    groups = sorted({c["group"] for c in cases})
    blocks = np.zeros((len(groups),2))
    for c in cases:
        blocks[groups.index(c["group"])] += [c[key]["dice"]-c["E0"]["dice"],1]
    draws = np.random.default_rng(42).multinomial(len(groups),np.full(len(groups),1/len(groups)),10000)
    delta,n = (draws@blocks).T
    return dict(n=len(cases),groups=len(groups),wins=int(sum(blocks[:,0]>0)),
                losses=int(sum(blocks[:,0]<0)),delta95=np.quantile(delta/n,[.025,.975]).tolist(),
                localized_empty_overlap=sum(c["top1"]>=.1 and not c[key]["tp"] for c in cases),
                top1=sum(c["top1"]>=.1 for c in cases),
                **{k:summarize([c[k] for c in cases]) for k in ("E0",key,"oracle")})


def main():
    records = rows(ROOT/"outputs/balanced_500/balanced_500_manifest.csv")
    links = grouped(records)
    original = {r["group_id"] for r in rows(ROOT/"project_data/metadata/annotation_set.csv")
                if r["split"]=="train" and r["cohort_round"]=="1"}
    blocked = {links[r["image"]] for r in records if r["group_id"] in original}
    for folder,key in [("stone_proposals","ranked"),("cyst_regions","candidate")]:
        base = ROOT/"outputs"/folder
        cases = read(base/"cases.json")
        seen = {}
        for c in cases:
            g = links[c.get("name",c.get("image"))]
            if g!=c["group"] or seen.setdefault(g,c["fold"])!=c["fold"]:
                raise ValueError("Inconsistent linked groups")
        subsets = {"all":cases,"transfer":[c for c in cases if c["group"] not in blocked]}
        for f in sorted(set(seen.values())):
            subsets[str(f)] = [c for c in cases if c["fold"]==f]
        report = {k:compare(v,key) for k,v in subsets.items() if v}
        (base/"paired.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        for k,r in report.items():
            print(folder,k,r["n"],r["groups"],r["wins"],r["losses"],r["localized_empty_overlap"],
                  np.round([r["E0"]["dice"],r[key]["dice"],r["oracle"]["dice"],*r["delta95"]],5))


if __name__=="__main__":
    main()
