"""Compare frozen routed systems on the same validation cases without selecting on test."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from common import CLASSES, write_json
from target600_evaluate import summarize


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def record(row):
    tp, fp, fn = (int(row[k]) for k in ("tp","fp","fn"))
    return {"source":row["source"], "group_id":row["group_id"], "image_class":row["image_class"],
            "lesion":row["lesion"], "tp":tp, "fp":fp, "fn":fn,
            "fp_components":int(row["fp_components"]),
            "dice":float(row["dice"]) if row["dice"] else None,
            "iou":float(row["iou"]) if row["iou"] else None, "detected":bool(tp)}


def empty(row):
    n = row["tp"] + row["fn"]
    return {**row, "tp":0, "fp":0, "fn":n, "fp_components":0,
            "dice":0. if n else None, "iou":0. if n else None, "detected":False}


def indexed(rows):
    return {(r["source"],r["lesion"]):r for r in rows}


def stone_record(base, student):
    tp,fp,fn = (int(student[k]) for k in ("tp","fp","fn"))
    return {**base, "tp":tp,"fp":fp,"fn":fn, "fp_components":int(student["false_components"]),
            "dice":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            "iou":tp/(tp+fp+fn) if tp+fp+fn else None, "detected":bool(tp)}


def bootstrap(reference, candidate, repeats=2000):
    """Paired resampling of frozen groups. Groups are not confirmed patient IDs."""
    groups = defaultdict(list)
    for key, row in reference.items():
        if row["image_class"] == row["lesion"]:
            groups[row["group_id"]].append((row["lesion"], row["dice"] or 0., candidate[key]["dice"] or 0.))
    keys = list(groups)
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(repeats):
        values = defaultdict(list)
        for index in rng.integers(0, len(keys), size=len(keys)):
            for cls, a, b in groups[keys[index]]:
                values[cls].append(b-a)
        if all(values[c] for c in CLASSES[1:]):
            deltas.append([np.mean(values[c]) for c in CLASSES[1:]])
    array = np.asarray(deltas)
    if not len(array):
        return {}
    return {c:np.quantile(array[:,i], [.025,.975]).tolist() for i,c in enumerate(CLASSES[1:])} | {
        "macro":np.quantile(array.mean(axis=1), [.025,.975]).tolist(), "groups":len(keys),
        "resamples":len(array)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("training","routing","e0","yolo","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--new-yolo",type=Path)
    args=p.parse_args()
    e0=indexed([record(r) for r in read(args.e0)])
    yolo=indexed([record(r) for r in read(args.yolo)])
    routing={r["source"]:r["category"] for r in read(args.routing)}
    if e0.keys() != yolo.keys():
        raise ValueError("Baseline and YOLO cases differ")
    models={"E0":e0}
    yolo_versions={"prior":yolo}
    if args.new_yolo:
        new=indexed([record(r) for r in read(args.new_yolo)])
        if set(new) != {key for key in e0 if key[1] in ("Cyst","Tumor")}:
            raise ValueError("New YOLO cases differ")
        yolo_versions["expanded"]=new
    for version, ct in yolo_versions.items():
        hybrid={}
        for key, base in e0.items():
            source, lesion=key
            if lesion=="Stone":
                hybrid[key]=base
            elif routing[source] != lesion:
                hybrid[key]=empty(base)
            else:
                hybrid[key]=ct[key]
        models[version+"_YOLO_Cyst_Tumor_E0_Stone"]=hybrid
    for arm in ("full","patch"):
        student={r["source"]:r for r in read(args.training/(arm+"_per_image.csv")) if r["mode"]=="routed"}
        if set(student) != set(routing):
            raise ValueError("Student and routing cases differ")
        for version, ct in yolo_versions.items():
            combined={}
            for key, base in e0.items():
                source, lesion=key
                if int(student[source]["truth"]) != base["tp"]+base["fn"] and lesion=="Stone":
                    raise ValueError("Stone reference area mismatch")
                if routing[source] != lesion:
                    combined[key]=empty(base)
                elif lesion=="Stone":
                    combined[key]=stone_record(base,student[source])
                else:
                    combined[key]=ct[key]
            models[version+"_YOLO_"+arm+"_Stone"]=combined
    report={"split":"reused frozen validation", "reference":"unverified automatic masks",
            "sealed_test_used":False, "models":{}, "paired_group_bootstrap_95pct_delta_vs_E0":{}}
    for name, rows in models.items():
        report["models"][name]=summarize(list(rows.values()))
        if name!="E0":
            report["paired_group_bootstrap_95pct_delta_vs_E0"][name]=bootstrap(e0,rows)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.out,report)
    with (args.out.parent/"per_image_deltas.csv").open("w",encoding="utf-8",newline="") as stream:
        fields=["model","source","group_id","image_class","lesion","e0_dice","candidate_dice","delta_dice",
                "e0_tp","e0_fp","candidate_tp","candidate_fp","candidate_fn"]
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for name, candidate in models.items():
            if name=="E0":
                continue
            for key, base in e0.items():
                current=candidate[key]
                writer.writerow({"model":name,"source":key[0],"group_id":base["group_id"],
                    "image_class":base["image_class"],"lesion":key[1],"e0_dice":base["dice"],
                    "candidate_dice":current["dice"],
                    "delta_dice":(current["dice"] or 0)-(base["dice"] or 0),
                    "e0_tp":base["tp"],"e0_fp":base["fp"],
                    "candidate_tp":current["tp"],"candidate_fp":current["fp"],"candidate_fn":current["fn"]})
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
