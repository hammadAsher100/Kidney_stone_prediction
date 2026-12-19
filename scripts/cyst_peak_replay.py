"""Replay frozen Cyst heads on training data only, retaining all local peaks."""
import json
import math
from time import perf_counter
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
import yaml

from cyst_regions import ROOT, rows, grouped, training, check, read, load, OUT as BASE
from cyst_masks import detector, encoder, extract, iou
from cyst_heatmap import SIDE
import sys
sys.path.insert(0,str(ROOT))
from src.kidney_ct.inference import load_classifier,predict

OUT = ROOT/"outputs/cyst_search"


def normals(cases):
    records = rows(ROOT/"outputs/balanced_500/balanced_500_manifest.csv")
    links = grouped(records)
    seen = {r["group"] for r in cases}
    frozen = {r["relative_path"]:r for r in rows(ROOT/"project_data/metadata/splits.csv")
              if r["split"]=="train" and r["class"]=="Normal" and r["is_duplicate_excluded"]=="false"}
    rng = np.random.default_rng(42)
    rng.shuffle(records)
    result = []
    for r in records:
        name = r["image"]
        g = links[name]
        if name not in frozen or g in seen or r["split"]!="train" or r["class"]!="Normal":
            continue
        check(ROOT/"project_data"/name,r["image_sha256"])
        check(ROOT/r["mask_path"],r["mask_sha256"])
        with Image.open(ROOT/r["mask_path"]) as mask:
            if np.asarray(mask).any():
                raise ValueError(name)
        seen.add(g)
        result.append(dict(name=name,group=g,fold=len(result)%4,boxes=[],source="Normal",transfer=False))
        if len(result)==64:
            break
    if len(result)!=64:
        raise ValueError("Unexpected Normal controls")
    return result


def decode(out,shape):
    h,w = shape
    score = out[0]
    peak = score==F.max_pool2d(score[None],3,1,1)[0]
    result = []
    for idx in score.masked_fill(~peak,-torch.inf).flatten().argsort(descending=True):
        j,i = divmod(int(idx),SIDE)
        if not peak[j,i]:
            break
        dx,dy,lw,lh = out[1:,j,i].numpy()
        x,y = (i+.5+dx)*w/SIDE,(j+.5+dy)*h/SIDE
        a,b = np.exp(np.clip([lw,lh],-4,math.log(SIDE)))*[w/SIDE,h/SIDE]
        l,t = max(0,min(w-1,math.floor(x-a/2))),max(0,min(h-1,math.floor(y-b/2)))
        box = [l,t,max(l+1,min(w,math.ceil(x+a/2))),max(t+1,min(h,math.ceil(y+b/2)))]
        result.append([box,float(score[j,i])])
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    cases = training()
    prior = {r["name"]:r for r in read(BASE/"cases.json")}
    cfg = yaml.safe_load((ROOT/"configs/config.yaml").read_text())
    classifier = load_classifier(ROOT,cfg["app"])
    net = encoder()
    heads = [detector(i) for i in range(4)]
    data = []
    for r in cases+normals(cases):
        with Image.open(ROOT/"project_data"/r["name"]) as im:
            rgb = im.convert("RGB")
        start = perf_counter()
        label = predict(rgb,classifier).category
        route_ms = 1000*(perf_counter()-start)
        start = perf_counter()
        gray = np.asarray(rgb.convert("L"))
        out = heads[r["fold"]](extract(net,gray)[None])[0]
        peaks = decode(out,gray.shape)
        ms = 1000*(perf_counter()-start)
        if r["boxes"] and [p[0] for p in peaks[:3]]!=prior[r["name"]]["proposals"]:
            raise ValueError(r["name"])
        data.append(dict(**r,route=label,route_ms=route_ms,heat_ms=ms,peaks=peaks))
        if len(data)%50==0:
            print(len(data),flush=True)
    (OUT/"peaks.json").write_text(json.dumps(data))
    for t in (.1,.5):
        print(t,[sum(any(iou(p[0],b)>=t for p in r["peaks"][:k] for b in r["boxes"])
                     for r in data) for k in (1,3,5,None)])


if __name__=="__main__":
    main()
