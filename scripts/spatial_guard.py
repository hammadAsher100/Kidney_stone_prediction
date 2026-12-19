"""Veto removal when an aligned stride perturbation supports the original component."""
import argparse
import csv
import json
import numpy as np
from PIL import Image
import torch
import yaml

from spatial_views import ROOT,OUT,training,development,read,load_segmenter
from spatial_decode import decode,counts,interval,summarize,guard
from src.kidney_ct.inference import segmenter_tensor,decode_logits
from src.kidney_ct.preprocessing import Letterbox
from src.kidney_ct.segmentation import restore_mask


@torch.inference_mode()
def supports(im,base):
    x = segmenter_tensor(im,base.preprocessing).unsqueeze(0)
    box = Letterbox(512,0)
    votes = np.zeros(im.size[::-1],bool)
    for dy,dx in ((16,0),(0,16)):
        moved = torch.full_like(x,-1)
        moved[...,dy:,dx:] = x[...,:512-dy,:512-dx]
        raw = decode_logits(base.model(moved)[0],base.offsets,1)
        back = torch.zeros_like(raw)
        back[:512-dy,:512-dx] = raw[dy:,dx:]
        votes |= np.asarray(restore_mask(back,box,im.size))==1
    return votes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.validation and not read(OUT/"guard_train.json")["qualified"]:
        raise ValueError("No qualification")
    split = "val" if args.validation else "train"
    cfg = yaml.safe_load((ROOT/"configs/config.yaml").read_text())
    sha = read(ROOT/"outputs/gpu/cuda_probe.json")["sha256"]
    if cfg["segmentation"]["checkpoint_sha256"]!=sha["segmenter"]:
        raise ValueError("E0 changed")
    model = load_segmenter(ROOT,cfg["segmentation"],classifier_sha256=sha["classifier"])
    rows = []
    for name,g,part,image,y,a in development() if args.validation else training():
        old = a==1
        with np.load(OUT/split/(name.split("/")[-1].split(".")[0]+".npz")) as d:
            if (str(d["image"])!=name or str(d["checkpoint"])!=sha["segmenter"]
                    or not np.array_equal(old,d["old"])):
                raise ValueError(name)
            remote = decode(old,d["mirror"],"remote")
        changed = not np.array_equal(old,remote)
        new = guard(old,remote,supports(image,model)) if changed else old
        base = counts(y==1,old)
        r = counts(y==1,new)
        rows.append(dict(image=name,group=g,part=part,checked=changed,
                         baseline=base["dice"],fp_change=r["fp"]-base["fp"],**r))
        if len(rows)%20==0:
            print(len(rows),flush=True)
    expected = {"val":20} if args.validation else {"original":108,"transfer":92}
    report = {}
    for part,n in expected.items():
        sample = [r for r in rows if r["part"]==part]
        if len(sample)!=n:
            raise ValueError(part)
        report[part] = dict(**summarize(sample),**interval(sample),
                            checked=sum(r["checked"] for r in sample))
    if not args.validation:
        ref = read(OUT/"train.json")
        report["qualified"] = all(
            report[k]["detections"]==ref[k]["E0"]["detections"]
            and report[k]["fp"]<ref[k]["E0"]["fp"]
            and report[k]["false_components"]<ref[k]["E0"]["false_components"]
            and report[k]["precision"]>=ref[k]["E0"]["precision"]
            and report[k]["dice"]>=ref[k]["E0"]["dice"] for k in expected)
    with (OUT/f"guard_{split}.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (OUT/f"guard_{split}.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
