"""Cross-fit the extremal region model and replay unchanged pixel segmentation."""
from collections import Counter
from hashlib import sha256
import json
from time import perf_counter

import cv2
import joblib
import numpy as np
from PIL import Image
from cyst_extremal import regions,fit,ranked,overlap
from cyst_regions import ROOT,OUT as BASE,read,load
from cyst_masks import train_pixels,segment,counts,iou

OUT = ROOT/"outputs/cyst_search"


def image(r):
    if r["boxes"]:
        return load(r)[:2]
    with Image.open(ROOT/"project_data"/r["name"]) as im:
        return np.asarray(im.convert("L")),np.zeros((im.height,im.width),bool)


def score(im,y,items,pixels,r,elapsed):
    start = perf_counter()
    pred = segment(im,items[0][0],pixels) if items else np.zeros_like(y)
    ms = elapsed+1000*(perf_counter()-start)
    combined = pred.copy()
    for box,_ in items[1:3]:
        combined |= segment(im,box,pixels)
    # Everything below is offline evaluation.
    return dict(top=items[:5],single=counts(y,pred),union=counts(y,combined),
                routed_ms=r["route_ms"]+(ms if r["route"]=="Cyst" else 0))


def baseline_on_misroute(r):
    import torch
    import yaml
    from cyst_peak_replay import ROOT,load_classifier,predict
    from src.kidney_ct.inference import load_segmenter,predict_mask
    torch.set_num_threads(2)
    cfg = yaml.safe_load((ROOT/"configs/config.yaml").read_text())
    classifier = load_classifier(ROOT,cfg["app"])
    segmenter = load_segmenter(ROOT,cfg["segmentation"],classifier_sha256=cfg["app"]["checkpoint_sha256"])
    with Image.open(ROOT/"project_data"/r["name"]) as source:
        rgb = source.convert("RGB")
    label = predict(rgb,classifier).category
    if label!=r["route"]:
        raise ValueError("Classifier changed")
    return np.asarray(predict_mask(rgb,segmenter,category=label))>0


def main(folds_to_run=range(4),resume=None):
    cv2.setNumThreads(1)
    rows = read(OUT/"peaks.json")
    saved = {r["name"]:r for r in read(BASE/"cases.json")}
    similarity = {r["image"]:r["correlation"] for r in read(BASE/"retrieval.json")}
    hist = Counter(r["group"] for r in rows)
    folds = {}
    samples = []
    for r in rows:
        if folds.setdefault(r["group"],r["fold"])!=r["fold"]:
            raise ValueError("Linked group crosses folds")
        im,_ = image(r)
        start = perf_counter()
        b,x = regions(im)
        r["extract_ms"] = 1000*(perf_counter()-start)
        samples.append((b,x,r["boxes"],1/hist[r["group"]]))
    print("Candidates",sum(len(s[0]) for s in samples),flush=True)
    for f in folds_to_run:
        train = [r for r in rows if r["fold"]!=f and r["boxes"]]
        path = OUT/f"model{f}.joblib"
        if resume and f in resume:
            if sha256(path.read_bytes()).hexdigest()!=resume[f]:
                raise ValueError("Checkpoint changed")
            rank,pixels = joblib.load(path)
        else:
            rank = fit([s for s,r in zip(samples,rows) if r["fold"]!=f])
            pixels = train_pixels(train)
            joblib.dump((rank,pixels),path,compress=1)
        result = []
        for r,(b,x,truth,_) in zip(rows,samples):
            if r["fold"]!=f:
                continue
            im,y = image(r)
            start = perf_counter()
            proposals = ranked(rank,b,x)
            ms = r["extract_ms"]+1000*(perf_counter()-start)
            ext = score(im,y,proposals,pixels,r,ms)
            old = score(im,y,r["peaks"],pixels,r,r["heat_ms"])
            for output,boxes in ((ext,b),(old,[p[0] for p in r["peaks"]])):
                output["coverage"] = float(overlap(boxes,truth).max(initial=0))
                output["n"] = len(boxes)
            if truth:
                baseline = saved[r["name"]]
                if baseline["candidate"]!=old["single"] or r["route"]!="Cyst":
                    raise ValueError("Heatmap replay mismatch")
                e0 = baseline["E0"]
            else:
                e0 = counts(y,baseline_on_misroute(r) if r["route"]!="Normal" else np.zeros_like(y))
            result.append(dict(**{k:r[k] for k in ("name","group","source","fold","transfer","route","boxes")},
                           correlation=similarity.get(r["name"]),E0=e0,heat=old,ext=ext))
        (OUT/f"fold{f}.json").write_text(json.dumps(dict(sha256=sha256(path.read_bytes()).hexdigest(),
                                                      cases=result)))
        print(f,len(result),flush=True)


if __name__=="__main__":
    main()
