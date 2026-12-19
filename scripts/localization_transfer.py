"""Test the fixed Tumor fallback on disjoint, moderate-tier training groups."""
import csv
from dataclasses import replace
from hashlib import sha256
import json
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import torch
import yaml

from localization_cases import ROOT, OUT, check, read
from localization_filter import grouped
from localization_score import consensus, counts, summarize

sys.path.insert(0,str(ROOT))
from src.kidney_ct.inference import load_classifier, load_segmenter, load_unet, predict, predict_mask


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def cohort():
    base = ROOT/"outputs/balanced_500"
    manifest = base/"balanced_500_manifest.csv"
    check(manifest,read(base/"balanced_500_verification_report.json")["manifest_sha256"])
    probe = read(ROOT/"outputs/gpu/cuda_probe.json")["sha256"]
    split = ROOT/"project_data/metadata/splits.csv"
    check(split,probe["split"])
    frozen = {r["relative_path"]:r for r in rows(split) if r["split"]=="train"}
    records = rows(manifest)
    with ZipFile(ROOT/"outputs/gpu/kidney_gpu.zip") as z:
        data = z.read("package.json")
    if sha256(data).hexdigest()!=probe["package_manifest"]:
        raise ValueError("Unexpected package")
    package = json.loads(data)
    a_train = {s["item"]["image"] for s in package["samples"] if s["item"]["split"]=="train"}
    if a_train!={r["image"] for r in records if r["confidence_tier"]=="high"}:
        raise ValueError("A sample list changed")
    original = {r["group_id"] for r in rows(ROOT/"project_data/metadata/annotation_set.csv")
                if r["split"]=="train" and r["cohort_round"]=="1"}
    linked = grouped(records)
    blocked = {linked[r["image"]] for r in records if r["image"] in a_train or r["group_id"] in original}
    for r in records:
        if r["class"]!="Tumor" or r["confidence_tier"]!="moderate" or linked[r["image"]] in blocked:
            continue
        rule = frozen[r["image"]]
        if (r["split"]!="train" or rule["group_id"]!=r["group_id"] or rule["class"]!="Tumor"
                or rule["is_duplicate_excluded"]!="false" or r["eligibility_status"]!="eligible_train_proxy"):
            raise ValueError(r["image"])
        yield r,linked[r["image"]]


def main():
    torch.set_num_threads(4)
    cfg = yaml.safe_load((ROOT/"configs/config.yaml").read_text())
    arm = read(ROOT/"outputs/gpu/colab/validation.json")
    if cfg["segmentation"]["checkpoint_sha256"]!=arm["checkpoint"]:
        raise ValueError("Baseline changed")
    classifier = load_classifier(ROOT,cfg["app"])
    e0 = load_segmenter(ROOT,cfg["segmentation"],classifier_sha256=cfg["app"]["checkpoint_sha256"])
    path = ROOT/"outputs/gpu/colab/A/last.ckpt"
    check(path,arm["tumor_routing"]["A"]["sha256"])
    net = load_unet(ROOT/cfg["segmentation"]["checkpoint"])
    net.model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    other = replace(e0,model=net.model.eval())
    scores = {"E0":[],"StableA":[]}
    changes = []
    for r,group in cohort():
        path = ROOT/"project_data"/r["image"]
        check(path,r["image_sha256"])
        check(ROOT/r["mask_path"],r["mask_sha256"])
        with Image.open(path) as im, Image.open(ROOT/r["mask_path"]) as mask:
            image = im.convert("RGB")
            truth = np.asarray(mask)==2
        if sha256(f"RGB:{image.width}:{image.height}:".encode()+image.tobytes()).hexdigest()!=r["decoded_pixel_sha256"]:
            raise ValueError(path)
        category = predict(image,classifier).category
        old = np.asarray(predict_mask(image,e0,category=category))
        new = old
        rescue = category=="Tumor" and not old.any()
        if rescue:
            b = np.asarray(predict_mask(image,other,category=category))
            flip = np.asarray(predict_mask(ImageOps.mirror(image),other,category=category))[:,::-1]
            new = consensus(b,flip)
        for name,p in (("E0",old),("StableA",new)):
            scores[name].append(counts(truth,p==2))
        changes.append(dict(image=r["image"],group=group,rescue=rescue,label=category,
                            delta=scores["StableA"][-1]["dice"]-scores["E0"][-1]["dice"],
                            fp=scores["StableA"][-1]["fp"]-scores["E0"][-1]["fp"]))
    result = {name:summarize(records) for name,records in scores.items()}
    result.update(groups=len({r["group"] for r in changes}),cases=len(changes),
                  eligible=sum(r["rescue"] for r in changes),improved=sum(r["delta"]>0 for r in changes))
    print(result)
    result["changes"]=changes
    (OUT/"transfer.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
