"""Compare full-frame and native-patch Stone segmentation at equal update budgets."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageFilter
import torch
from torch import nn
from torch.nn import functional as F


def block(a, b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False), nn.GroupNorm(4,b), nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False), nn.GroupNorm(4,b), nn.ReLU())


class StoneUNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (12, 24, 48, 96)
        self.enc = nn.ModuleList(block(a,b) for a,b in zip((2,*widths), widths))
        self.dec = nn.ModuleList(block(a+b,b) for a,b in zip(widths[:0:-1], widths[-2::-1]))
        self.head = nn.Conv2d(12,1,1)

    def forward(self, x):
        highpass = x - F.avg_pool2d(x, 9, stride=1, padding=4)
        x = torch.cat((x, highpass), 1)
        features = []
        for i, layer in enumerate(self.enc):
            x = layer(x)
            features.append(x)
            if i < len(self.enc)-1:
                x = F.max_pool2d(x,2)
        for layer, skip in zip(self.dec, reversed(features[:-1])):
            x = layer(torch.cat((F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip),1))
        return self.head(x)[:,0]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def letterbox(image, mask, side=384):
    h,w = image.shape
    scale = side/max(w,h)
    nw,nh = max(1,round(w*scale)), max(1,round(h*scale))
    left,top = (side-nw)//2,(side-nh)//2
    x = np.zeros((side,side), np.float32)
    y = np.zeros_like(x)
    x[top:top+nh,left:left+nw] = np.asarray(Image.fromarray(image).resize((nw,nh),Image.Resampling.BILINEAR))/255
    # BOX preserves fractional foreground coverage for very small native masks.
    y[top:top+nh,left:left+nw] = np.asarray(Image.fromarray(mask.astype("float32")).resize((nw,nh),Image.Resampling.BOX))
    return x,y,(left,top,nw,nh,w,h)


def patch(image, mask, center, side=192):
    h,w = image.shape
    cy,cx = center
    top,left = max(0,min(int(cy)-side//2,max(0,h-side))), max(0,min(int(cx)-side//2,max(0,w-side)))
    x,y = image[top:top+side,left:left+side],mask[top:top+side,left:left+side]
    return (np.pad(x, ((0,side-x.shape[0]),(0,side-x.shape[1]))).astype("float32")/255,
            np.pad(y, ((0,side-y.shape[0]),(0,side-y.shape[1]))).astype("float32"))


class Cohort:
    def __init__(self, root):
        self.root = root
        self.rows = read_csv(root/"manifest.csv")
        self.train = [r for r in self.rows if r["split"] == "train"]
        self.val = [r for r in self.rows if r["split"] == "val"]
        if not self.train or not self.val or ({r["group_id"] for r in self.train} & {r["group_id"] for r in self.val}):
            raise ValueError("Missing or overlapping frozen splits")
        if len({r["pixel_sha256"] for r in self.rows}) != len(self.rows):
            raise ValueError("Duplicate decoded images")
        self.positive = [r for r in self.train if r["class"] == "Stone"]
        self.negative = [r for r in self.train if r["class"] != "Stone"]
        if not self.positive or not self.negative:
            raise ValueError("Stone and non-Stone training examples required")

    @lru_cache(maxsize=256)
    def load(self, image_path, mask_path):
        with Image.open(self.root/image_path) as im, Image.open(self.root/mask_path) as ma:
            image = np.asarray(im.convert("L")).copy()
            mask = (np.asarray(ma) == 3).astype("uint8")
        if image.shape != mask.shape:
            raise ValueError("Image/mask geometry mismatch")
        return image,mask

    def sample(self, rng, arm):
        mode = rng.random()
        row = rng.choice(self.positive if mode < .75 else self.negative)
        image,mask = self.load(row["image"],row["mask"])
        if arm == "full":
            x,y,_ = letterbox(image,mask)
        else:
            if mode < .5 and mask.any():
                yy,xx = np.where(mask)
                j = rng.randrange(len(yy))
                center = (int(yy[j])+rng.randint(-32,32),int(xx[j])+rng.randint(-32,32))
            else:
                # Sample bright native pixels to expose the model to hard negatives.
                ys,xs = np.where((image >= np.quantile(image,.95)) & (image > 0) & (mask == 0))
                if len(ys):
                    j = rng.randrange(len(ys)); center = (int(ys[j]),int(xs[j]))
                else:
                    center = (image.shape[0]//2,image.shape[1]//2)
            x,y = patch(image,mask,center)
        if rng.random() < .5:
            x,y = np.fliplr(x).copy(),np.fliplr(y).copy()
        weight = {"teacher_proxy": .5, "unverified_yolo": .65, "existing_qc_proxy": .75}.get(row["confidence_tier"],1.)
        return x,y,weight


@torch.inference_mode()
def predict(model, image, arm, device):
    h,w = image.shape
    if arm == "full":
        x,_,(left,top,nw,nh,_,_) = letterbox(image,np.zeros_like(image))
        logits = model(torch.from_numpy(x)[None,None].to(device))[:,None]
        return (F.interpolate(logits[:,:,top:top+nh,left:left+nw],size=(h,w),mode="bilinear",align_corners=False)[0,0].cpu().numpy() >= 0)
    side,stride = 192,128
    def positions(n):
        return sorted(set([*range(0,max(1,n-side+1),stride),max(0,n-side)]))
    locations = [(y,x) for y in positions(h) for x in positions(w)]
    padded = np.pad(image, ((0,max(0,side-h)),(0,max(0,side-w))))
    accum = np.zeros(padded.shape,np.float32); weight = np.zeros_like(accum)
    window = np.maximum(np.outer(np.hanning(side),np.hanning(side)),.1).astype("float32")
    for start in range(0,len(locations),8):
        batch = locations[start:start+8]
        tiles = np.stack([padded[y:y+side,x:x+side] for y,x in batch]).astype("float32")/255
        logits = model(torch.from_numpy(tiles[:,None]).to(device)).cpu().numpy()
        for (y,x),logit in zip(batch,logits):
            accum[y:y+side,x:x+side] += logit*window
            weight[y:y+side,x:x+side] += window
    return (accum[:h,:w]/weight[:h,:w]) >= 0


def evaluate(model, cohort, arm, device, routing):
    import cv2
    model.eval()
    records = []
    for row in cohort.val:
        image,truth = cohort.load(row["image"],row["mask"])
        truth = truth.astype(bool)
        raw = predict(model,image,arm,device)
        for mode in ("ungated", "routed"):
            pred = raw if mode == "ungated" or routing[row["source"]] == "Stone" else np.zeros_like(raw)
            tp,fp,fn = (int(a.sum()) for a in (pred & truth,pred & ~truth,~pred & truth))
            n, _ = cv2.connectedComponents(pred.astype("uint8"))
            false_n, _ = cv2.connectedComponents((pred & ~truth).astype("uint8"))
            records.append(dict(source=row["source"],group_id=row["group_id"],image_class=row["class"],mode=mode,
                                tp=tp,fp=fp,fn=fn,truth=int(truth.sum()),components=n-1,false_components=false_n-1,
                                dice=2*tp/max(1,2*tp+fp+fn)))
    return records


def summarize(rows):
    positive = [r for r in rows if r["truth"] > 0]
    tiny = [r for r in positive if r["truth"] < 20]
    normal = [r for r in rows if r["image_class"] == "Normal"]
    tp,fp = sum(r["tp"] for r in rows),sum(r["fp"] for r in rows)
    return {"positive_images": len(positive), "positive_mean_dice": float(np.mean([r["dice"] for r in positive])) if positive else None,
            "tiny_images": len(tiny), "tiny_mean_dice": float(np.mean([r["dice"] for r in tiny])) if tiny else None,
            "sensitivity": sum(r["tp"]>0 for r in positive)/max(1,len(positive)),
            "pixel_precision": tp/max(1,tp+fp), "false_positive_pixels": fp,
            "false_components": sum(r["false_components"] for r in rows),
            "normal_false_positive_pixels": sum(r["fp"] for r in normal)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True); p.add_argument("--routing",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True); p.add_argument("--device",default="cpu")
    p.add_argument("--updates",type=int,default=1200); p.add_argument("--batch",type=int,default=2)
    args=p.parse_args()
    if args.out.exists() or args.updates < 1 or args.batch < 1:
        p.error("Use a new output directory and positive budget")
    if args.device == "cpu": torch.set_num_threads(min(4,torch.get_num_threads()))
    cohort=Cohort(args.data); routing={r["source"]:r["category"] for r in read_csv(args.routing)}
    if any(r["source"] not in routing for r in cohort.val): p.error("Incomplete validation routing")
    args.out.mkdir(parents=True)
    report={"updates_per_arm":args.updates,"batch":args.batch,"reference":"unverified automatic masks", "sealed_test_used":False,"arms":{}}
    for arm in ("full","patch"):
        torch.manual_seed(42); rng=random.Random(42)
        model=StoneUNet().to(args.device); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.updates)
        model.train()
        for step in range(args.updates):
            samples=[cohort.sample(rng,arm) for _ in range(args.batch)]
            x=torch.from_numpy(np.stack([s[0] for s in samples]))[:,None].to(args.device)
            y=torch.from_numpy(np.stack([s[1] for s in samples])).to(args.device)
            weights=torch.tensor([s[2] for s in samples],device=args.device)
            logits=model(x)
            ce=F.binary_cross_entropy_with_logits(logits,y,pos_weight=logits.new_tensor(8.),reduction="none").mean((1,2))
            prob=logits.sigmoid(); dice=1-(2*(prob*y).sum((1,2))+1)/((prob+y).sum((1,2))+1)
            loss=((ce+dice)*weights).sum()/weights.sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); scheduler.step()
            if (step+1)%200 == 0: print(arm,step+1,float(loss.detach()),flush=True)
        torch.save({"state_dict":model.cpu().state_dict(),"arm":arm,"updates":args.updates,"seed":42},args.out/(arm+".pt"))
        model.to(args.device)
        rows=evaluate(model,cohort,arm,args.device,routing)
        with (args.out/(arm+"_per_image.csv")).open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        report["arms"][arm]={mode:summarize([r for r in rows if r["mode"]==mode]) for mode in ("ungated","routed")}
        (args.out/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__ == "__main__": main()
