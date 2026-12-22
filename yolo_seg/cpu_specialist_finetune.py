"""Run bounded, resumable CPU fine-tuning for three E0-initialized branches.

Uses only existing train mask artifacts plus Normal empty masks. Validation is
read for metrics only. All results are pseudo-reference agreement measurements.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CLASSES = {"Cyst": 1, "Tumor": 2, "Stone": 3}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_pair(row, data, class_id, side, augment, rng):
    with Image.open(data / row["image_path"]) as im:
        image = ImageOps.exif_transpose(im).convert("L")
    if row["mask_path"]:
        with Image.open(data / row["mask_path"]) as m:
            labels = np.asarray(ImageOps.exif_transpose(m).convert("L"))
    else:
        labels = np.zeros((image.height, image.width), dtype=np.uint8)
    if labels.shape != (image.height, image.width) or not set(np.unique(labels).tolist()).issubset({0,1,2,3}):
        raise ValueError(f"Invalid image or indexed-mask geometry: {row['image_path']}")
    scale = side / max(image.size)
    w, h = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    left, top = (side-w)//2, (side-h)//2
    x = Image.new("L", (side, side), 0)
    y = Image.new("L", (side, side), 0)
    x.paste(image.resize((w,h), Image.Resampling.BILINEAR), (left,top))
    y.paste(Image.fromarray((labels == class_id).astype(np.uint8)*255).resize((w,h), Image.Resampling.NEAREST), (left,top))
    if augment:
        if rng.random() < .5:
            x, y = ImageOps.mirror(x), ImageOps.mirror(y)
        angle = rng.uniform(-7,7)
        x = x.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
        y = y.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
        if rng.random() < .5:
            x = ImageEnhance.Contrast(ImageEnhance.Brightness(x).enhance(rng.uniform(.92,1.08))).enhance(rng.uniform(.92,1.08))
    xt = torch.from_numpy(np.asarray(x,dtype=np.float32).copy())[None]/127.5-1
    yt = torch.from_numpy((np.asarray(y).copy()>127).astype(np.int64))
    return xt, yt


def batch(rows, data, cid, side, rng):
    samples = [load_pair(r,data,cid,side,True,rng) for r in rows]
    return torch.stack([s[0] for s in samples]), torch.stack([s[1] for s in samples])


def metrics(model, rows, data, cid, side):
    model.eval(); inter=pred_n=truth_n=fp=normal_n=0
    with torch.inference_mode():
        for row in rows:
            x,y=load_pair(row,data,cid,side,False,random.Random(0))
            p=model(x[None])[0].argmax(0)
            truth=y.bool(); pred=p.bool()
            inter += int((truth & pred).sum()); pred_n += int(pred.sum()); truth_n += int(truth.sum())
            if row["class"]=="Normal":
                fp += int(pred.sum()); normal_n += pred.numel()
    dice=(2*inter+1)/(pred_n+truth_n+1) if truth_n else 0.0
    precision=inter/max(1,pred_n); sensitivity=inter/max(1,truth_n)
    return {"dice":dice,"pixel_precision":precision,"sensitivity":sensitivity,
            "false_positive_pixels_on_normal":fp,"normal_pixels":normal_n}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"project_data")
    p.add_argument("--out",type=Path,default=ROOT/"outputs/cpu_specialists_v1")
    p.add_argument("--updates",type=int,default=30)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--side",type=int,default=256)
    p.add_argument("--seed",type=int,default=411)
    args=p.parse_args()
    if args.out.exists(): p.error("Use a new output directory")
    if args.updates<1 or args.batch<2 or args.side%32: p.error("Invalid updates, batch, or side")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    split={r["image_path"]:r for r in read_rows(args.data/"compliance/split_train.csv")+read_rows(args.data/"compliance/split_val.csv")}
    mask_rows={r["image_path"]:r for r in read_rows(args.data/"metadata/image_mask_manifest.csv")}
    train=[]; val=[]
    for image,row in split.items():
        item={**row, "mask_path":mask_rows.get(image,{}).get("mask_path","")}
        if row["split"]=="train" and (row["class"]=="Normal" or item["mask_path"]): train.append(item)
        if row["split"]=="val" and (row["class"]=="Normal" or item["mask_path"]): val.append(item)
    from src.kidney_ct.networks import UNet
    payload=torch.load(ROOT/"app/assets/runtime/segmenter/best_checkpoint.pt",map_location="cpu",weights_only=True)
    args.out.mkdir(parents=True)
    results={"reference":"existing automatic masks and class-folder Normal empty masks","device":"cpu","updates_per_branch":args.updates,"side":args.side,"branches":{}}
    for name,cid in CLASSES.items():
        positives=[r for r in train if r["class"]==name and r["mask_path"]]
        negatives=[r for r in train if r["class"]=="Normal"]
        val_rows=[r for r in val if r["class"] in (name,"Normal")]
        if not positives or not negatives: raise ValueError(f"Missing train pool for {name}")
        model=UNet(payload["base_channels"],payload["encoder"])
        state=payload["state_dict"]; model.head=nn.Conv2d(model.head.in_channels,2,1)
        compatible={k:v for k,v in state.items() if not k.startswith("head.")}
        missing,unexpected=model.load_state_dict(compatible,strict=False)
        if unexpected or set(missing)!={"head.weight","head.bias"}: raise ValueError("E0 architecture mismatch")
        with torch.no_grad():
            model.head.weight[0].copy_(state["head.weight"][0]); model.head.bias[0].copy_(state["head.bias"][0])
            model.head.weight[1].copy_(state["head.weight"][cid]); model.head.bias[1].copy_(state["head.bias"][cid])
        model.train(); opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=1e-4)
        rng=random.Random(args.seed+cid); started=time.time(); losses=[]
        for step in range(args.updates):
            picked=[rng.choice(positives) for _ in range(args.batch//2)]+[rng.choice(negatives) for _ in range(args.batch-args.batch//2)]
            rng.shuffle(picked); x,y=batch(picked,args.data,cid,args.side,rng)
            opt.zero_grad(set_to_none=True); logits=model(x)
            ce=F.cross_entropy(logits,y,weight=logits.new_tensor([1.,2.]))
            prob=logits.softmax(1)[:,1]; gt=(y==1).float()
            dice=1-(2*(prob*gt).sum((1,2))+1)/(prob.sum((1,2))+gt.sum((1,2))+1)
            loss=ce+dice.mean(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); losses.append(float(loss.detach()))
        report=metrics(model,val_rows,args.data,cid,args.side)
        report.update({"train_positive_mask_artifacts":len(positives),"train_normal_negatives":len(negatives),"validation_images":len(val_rows),"seconds":time.time()-started,"mean_train_loss":float(np.mean(losses))})
        torch.save({"state_dict":model.cpu().state_dict(),"class":name,"class_id":cid,"source_checkpoint_sha256":hashlib.sha256((ROOT/"app/assets/runtime/segmenter/best_checkpoint.pt").read_bytes()).hexdigest(),"updates":args.updates,"side":args.side,"reference":results["reference"]},args.out/f"{name.lower()}_cpu_candidate.pt")
        results["branches"][name]=report
        (args.out/"metrics_partial.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
        print(name,json.dumps(report),flush=True)
    (args.out/"metrics.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(results,indent=2),flush=True)


if __name__=="__main__": main()
