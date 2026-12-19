"""Single fixed 79-image comparison. Candidate inference receives only image and classifier output."""
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import joblib
import numpy as np
import torch
import yaml

import cyst_masks as cyst
import stone_proposals as stone
from localization_cases import ROOT,NAMES,check,read,validation
from localization_score import average,bootstrap,counts,summarize
sys.path.insert(0,str(ROOT))
from src.kidney_ct.inference import load_classifier,load_segmenter,predict,predict_mask

OUT = ROOT/"outputs/region_validation"


def predict_region(gray,label,net,heads,pixels,stones):
    if label=="Cyst":
        proposals = cyst.locate(gray,net,heads)
        mask = cyst.segment(gray,proposals[0],pixels)
    elif label=="Stone":
        items = stone.proposals(gray)
        if not items:
            return [],np.zeros_like(gray,bool)
        scores = stones[0].predict([c[1] for c in items])
        order = np.argsort(-scores,kind="stable")
        proposals = [items[i][0] for i in order[:5]]
        mask = stone.segment(gray,items[order[0]],stones[1])
    else:
        raise ValueError(label)
    return proposals,mask


def metrics(rows):
    classes = {k:summarize([r for r in rows if r["channel"]==k]) for k in NAMES[1:]}
    return dict(classes=classes,delta95=bootstrap(rows),
                dice=average(classes.values(),"dice"),iou=average(classes.values(),"iou"),
                small=average([r for r in rows if r["channel"]=="Stone" and 0<r["truth"]<20],"dice"),
                normal_fp=sum(r["fp"] for r in rows if r["category"]=="Normal"),
                mean_ms=average(rows,"ms"),
                improved=sum(r["delta"]>0 for r in rows),worse=sum(r["delta"]<0 for r in rows))


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg = yaml.safe_load((ROOT/"configs/config.yaml").read_text())
    probe = read(ROOT/"outputs/gpu/cuda_probe.json")
    for key,model in (("classifier","app"),("segmenter","segmentation")):
        if cfg[model]["checkpoint_sha256"]!=probe["sha256"][key]:
            raise ValueError("Deployment changed")
    classifier = load_classifier(ROOT,cfg["app"])
    e0 = load_segmenter(ROOT,cfg["segmentation"],classifier_sha256=probe["sha256"]["classifier"])
    net = cyst.encoder()
    heads = [cyst.detector(f) for f in range(4)]
    def local_model(folder,file):
        check(folder/file,read(folder/"report.json")["sha256"])
        return joblib.load(folder/file)
    pixels = local_model(cyst.OUT,"pixels.joblib")
    stones = local_model(stone.OUT,"model.joblib")
    data = {k:[] for k in ("E0","Cyst","Stone")}
    detections = []
    for case,image,y,archived,_ in validation():
        start = perf_counter()
        label = predict(image,classifier).category
        classifier_ms = (perf_counter()-start)*1000
        if label!=case["label"]:
            raise ValueError("Classifier mismatch")
        start = perf_counter()
        old = np.asarray(predict_mask(image,e0,category=label)) if label!="Normal" else np.zeros_like(archived)
        old_ms = (perf_counter()-start)*1000+classifier_ms
        if not np.array_equal(archived,old):
            raise ValueError("E0 mismatch")
        candidate,ms,boxes = old,old_ms,[]
        if label in ("Cyst","Stone"):
            start = perf_counter()
            boxes,pred = predict_region(np.asarray(image.convert("L")),label,net,heads,pixels,stones)
            candidate = pred.astype(np.uint8)*NAMES.index(label)
            ms = (perf_counter()-start)*1000+classifier_ms
            np.savez_compressed(OUT/(Path(case["image"]).stem+".npz"),mask=candidate,boxes=boxes)
        # Scoring starts only after both predictions are fixed.
        for name in ("Cyst","Stone"):
            k = NAMES.index(name)
            gt = stone.boxes(y==k)
            proposals = boxes if label==name else []
            overlap = [max([stone.iou(b,t) for t in gt],default=0.) for b in proposals]
            detections.append(dict(image=case["image"],channel=name,route=label,positive=bool(gt),
                n=len(gt),offered=int(bool(proposals)),max_iou=max(overlap,default=0.),
                top1=overlap[0] if overlap else 0.,hit=bool(((candidate==k)&(y==k)).any())))
        for k,channel in enumerate(NAMES[1:],1):
            baseline = counts(y==k,old==k)
            for arm in data:
                use = arm==label
                row = counts(y==k,candidate==k) if use else baseline
                data[arm].append(dict(arm=arm,image=case["image"],group=case["group"],category=case["category"],
                    channel=channel,ms=ms if use else old_ms,baseline=baseline["dice"],
                    delta=(row["dice"] or 0)-(baseline["dice"] or 0),**row))
    result = {arm:metrics(rows) for arm,rows in data.items()}
    if abs(result["E0"]["dice"]-probe["E0"]["average"]["dice"])>1e-7:
        raise ValueError("Metric mismatch")
    for arm in ("Cyst","Stone"):
        subset = [r for r in detections if r["channel"]==arm]
        offered = sum(r["offered"] for r in subset)
        pos = sum(r["positive"] for r in subset)
        for threshold in (.1,.5):
            matched = sum(r["top1"]>=threshold for r in subset)
            result[arm][str(threshold)] = dict(offered=offered,matched=matched,positives=pos,
                image_recall=matched/pos,lesion_recall=matched/sum(r["n"] for r in subset),
                precision=matched/offered if offered else 0.,false_per_image=(offered-matched)/79,
                topk_hits=sum(r["max_iou"]>=threshold for r in subset),
                localized_no_hit=sum(r["top1"]>=threshold and not r["hit"] for r in subset))
    for filename,records in [("paired",sum(data.values(),[])),("boxes",detections)]:
        with (OUT/(filename+".csv")).open("w",newline="") as f:
            w = csv.DictWriter(f,fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)
    (OUT/"validation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print({k:v["dice"] for k,v in result.items()})


if __name__=="__main__":
    main()
