"""Explain failed transfer of the frozen A fallback. No threshold is fitted."""
import csv
from dataclasses import replace
import json
import numpy as np
from PIL import Image, ImageOps
import torch
import yaml

from localization_transfer import cohort, rows
from localization_cases import ROOT, OUT, read, validation, check
from localization_score import consensus
from src.kidney_ct.inference import load_segmenter,load_unet,mask_logits,predict_mask
from src.kidney_ct.preprocessing import Letterbox


def cases():
    ledger = rows(ROOT/"project_data/metadata/annotation_log.csv")
    for r,im,y,a,_ in validation():
        if r["category"]=="Tumor":
            if r["label"]!="Tumor":
                raise ValueError("Unexpected routing")
            source = next(t["method"] for t in ledger if t["image"]==r["image"])
            yield "val",r["image"],r["group"],source,im,y==2,not a.any()
    known = {r["image"]:r for r in read(OUT/"transfer.json")["changes"]}
    for r,g in cohort():
        name = r["image"]
        check(ROOT/"project_data"/name,r["image_sha256"])
        check(ROOT/r["mask_path"],r["mask_sha256"])
        with Image.open(ROOT/"project_data"/name) as source, Image.open(ROOT/r["mask_path"]) as mask:
            yield "transfer",name,g,r["annotation_method"],source.convert("RGB"),np.asarray(mask)==2,known[name]["rescue"]


def main():
    torch.set_num_threads(4)
    cfg = yaml.safe_load((ROOT/"configs/config.yaml").read_text())
    report = read(ROOT/"outputs/gpu/colab/validation.json")
    if cfg["segmentation"]["checkpoint_sha256"]!=report["checkpoint"]:
        raise ValueError("Changed E0")
    e0 = load_segmenter(ROOT,cfg["segmentation"],classifier_sha256=cfg["app"]["checkpoint_sha256"])
    path = ROOT/"outputs/gpu/colab/A/last.ckpt"
    check(path,report["tumor_routing"]["A"]["sha256"])
    net = load_unet(ROOT/cfg["segmentation"]["checkpoint"])
    net.model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    arm = replace(e0,model=net.model.eval())
    box = Letterbox(512,0)
    result = []
    for part,name,group,source,image,y,trigger in cases():
        back = np.asarray(box.inverse_mask(box.mask(Image.fromarray(y.astype("uint8"))),image.size))>0
        row = dict(part=part,image=name,group=group,source=source,trigger=trigger,
                   pixels=int(y.sum()),fraction=float(y.mean()),aspect=image.width/image.height,
                   roundtrip=2*int((back&y).sum())/int(y.sum()+back.sum()))
        if trigger:
            outputs = {}
            for key,model in [("e0",e0),("a",arm)]:
                logits = mask_logits(image,model)
                margin = (logits[2]+model.offsets[2])-(logits[0]+model.offsets[0])
                m = np.asarray(box.inverse_mask(Image.fromarray(margin.numpy()),image.size))
                outputs[key] = (m>0).astype("uint8")*2
                # Area-matched rank overlap is an oracle diagnostic, never a deployed rule.
                # Count all ties fractionally for a tie-independent comparison.
                size = int(y.sum())
                cutoff = np.partition(m.ravel(),-size)[-size]
                w = (size-int((m>cutoff).sum()))/int((m==cutoff).sum())
                row[key+"_top_area"] = (int((m[y]>cutoff).sum())+w*int((m[y]==cutoff).sum()))/size
                row[key+"_inside"] = float(m[y].max())
                row[key+"_outside"] = float(m[~y].max())
            if outputs["e0"].any():
                raise ValueError("Nonempty E0")
            mirror = np.asarray(predict_mask(ImageOps.mirror(image),arm,category="Tumor"))[:,::-1]
            stable = consensus(outputs["a"],mirror)>0
            proposed = outputs["a"]>0
            row.update(raw_fp=int((proposed&~y).sum()),raw_tp=int((proposed&y).sum()),
                       stable_tp=int((stable&y).sum()),
                       overlap_dice=2*int((proposed&y).sum())/int(proposed.sum()+y.sum()))
            row.update(raw=bool(outputs["a"].any()),raw_hit=bool(((outputs["a"]>0)&y).any()),
                       stable=bool(stable.any()),hit=bool((stable&y).any()),fp=int((stable&~y).sum()))
        result.append(row)
    data = {}
    for part in ("val","transfer"):
        all_rows = [r for r in result if r["part"]==part]
        subset = [r for r in all_rows if r["trigger"]]
        by_group = {}
        for r in subset:
            by_group.setdefault(r["group"],[]).append(r)
        hits = np.array([any(x["hit"] for x in group) for group in by_group.values()])
        data[part] = dict(total=len(all_rows),groups=len({r["group"] for r in all_rows}),
                          triggers=len(subset),trigger_groups=len(hits),hit_groups=int(hits.sum()),
                          min_resize=min(r["roundtrip"] for r in all_rows),
                          counts={k:sum(r[k] for r in subset) for k in
                                  ("raw","raw_hit","stable","hit","fp","raw_fp","raw_tp","stable_tp")},
                          medians={k:float(np.median([r[k] for r in subset])) for k in
                                   ("pixels","fraction","aspect","e0_top_area","a_top_area","a_inside","a_outside")})
    if [data[p]["triggers"] for p in ("val","transfer")]!=[9,4]:
        raise ValueError("Trigger set changed")
    dest = ROOT/"outputs/spatial_study"
    dest.mkdir(exist_ok=True)
    (dest/"tumor.json").write_text(json.dumps(data,indent=2))
    with (dest/"tumor.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in result for k in r)))
        writer.writeheader()
        writer.writerows(result)
    print(data)


if __name__=="__main__":
    main()
