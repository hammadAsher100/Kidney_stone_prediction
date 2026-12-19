"""Test alignment sensitivity at constant scale with four complementary stride phases."""
import sys
from pathlib import Path
from time import perf_counter
import json
import csv

import numpy as np
import torch
import yaml

if __package__:
    from .localization_cases import OUT, ROOT, NAMES, validation, read
    from .localization_score import counts, summarize, average, bootstrap
else:
    from localization_cases import OUT, ROOT, NAMES, validation, read
    from localization_score import counts, summarize, average, bootstrap

sys.path.insert(0,str(ROOT))
from src.kidney_ct.inference import load_segmenter, segmenter_tensor, decode_logits
from src.kidney_ct.segmentation import restore_mask
from src.kidney_ct.preprocessing import Letterbox


@torch.inference_mode()
def aligned(model,x):
    # Translate 16 pixels along each axis (half of encoder stride 32).
    # Discard invalid support on inversion. No periodic wrap and no rescaling.
    _,_,h,w = x.shape
    support = torch.zeros((h,w),dtype=x.dtype)
    scores = 0
    for dy,dx in [(0,0),(16,0),(0,16),(16,16)]:
        shifted = torch.full_like(x,-1)
        shifted[...,dy:,dx:] = x[...,:h-dy,:w-dx]
        logits = model(shifted)[0]
        if not dx and not dy:
            native = logits.clone()
            scores = torch.zeros_like(native)
        scores[:,:h-dy,:w-dx] += logits[:,dy:,dx:]
        support[:h-dy,:w-dx] += 1
    return native,scores/support


def main():
    torch.set_num_threads(4)
    cfg = yaml.safe_load((ROOT/"configs/config.yaml").read_text())
    probe = read(ROOT/"outputs/gpu/cuda_probe.json")
    if cfg["segmentation"]["checkpoint_sha256"]!=probe["sha256"]["segmenter"]:
        raise ValueError("E0 required")
    base = load_segmenter(ROOT,cfg["segmentation"],classifier_sha256=cfg["app"]["checkpoint_sha256"])
    box = Letterbox(512,0)
    rows = []
    folder = OUT/"phase"
    folder.mkdir(exist_ok=True)
    for case,im,y,a,_ in validation():
        name = Path(case["image"]).stem
        k = NAMES.index(case["label"])
        with np.load(OUT/"predictions"/(name+".npz")) as z:
            ms = float(z["t0"])
        pred = a
        if k in (1,3):
            start = perf_counter()
            x = segmenter_tensor(im,base.preprocessing).unsqueeze(0)
            native,mean = aligned(base.model,x)
            def decode(logits):
                return np.asarray(restore_mask(decode_logits(logits,base.offsets,k),box,im.size))
            pred = decode(mean)
            ms = (perf_counter()-start)*1000
            if not np.array_equal(decode(native),a):
                raise ValueError("Native alignment differs")
            np.savez_compressed(folder/(name+".npz"),mask=pred,ms=ms)
            print(name,flush=True)
        for j,channel in enumerate(NAMES[1:],1):
            old = counts(y==j,a==j)
            new = counts(y==j,pred==j)
            rows.append(dict(image=case["image"],group=case["group"],category=case["category"],
                             channel=channel,ms=ms,baseline=old["dice"],
                             delta=(new["dice"] or 0)-(old["dice"] or 0),**new))
    per = {name:summarize([r for r in rows if r["channel"]==name]) for name in NAMES[1:]}
    report = dict(classes=per,ci=bootstrap(rows),mean_ms=average(rows,"ms"),
                  dice=average(per.values(),"dice"),iou=average(per.values(),"iou"),
                  small=average([r for r in rows if r["channel"]=="Stone" and 0<r["truth"]<20],"dice"),
                  normal_fp=sum(r["fp"] for r in rows if r["category"]=="Normal"),
                  improved=sum(r["delta"]>0 for r in rows),worse=sum(r["delta"]<0 for r in rows))
    (OUT/"phase.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    with (OUT/"phase.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
