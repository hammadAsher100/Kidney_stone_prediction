"""Cache aligned E0 reflections on training Cysts and, separately, validation."""
import argparse
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np
from PIL import Image, ImageOps
import torch
import yaml

from localization_cases import ROOT, CACHE, read, check, validation
from localization_transfer import rows, grouped
sys.path.insert(0,str(ROOT))
from src.kidney_ct.inference import load_segmenter, predict_mask

OUT = ROOT/"outputs/spatial_study"


def training():
    base = ROOT/"outputs/balanced_500"
    path = base/"balanced_500_manifest.csv"
    check(path,read(base/"balanced_500_verification_report.json")["manifest_sha256"])
    split = ROOT/"project_data/metadata/splits.csv"
    check(split,read(ROOT/"outputs/gpu/cuda_probe.json")["sha256"]["split"])
    train = {r["relative_path"]:r for r in rows(split) if r["split"]=="train"}
    records = rows(path)
    linked = grouped(records)
    original = {r["group_id"] for r in rows(ROOT/"project_data/metadata/annotation_set.csv")
                if r["split"]=="train" and r["cohort_round"]=="1"}
    blocked = {linked[r["image"]] for r in records if r["group_id"] in original}
    cached = {r["image"]:r for r in read(CACHE/"train.json")}
    for r in records:
        if r["class"]!="Cyst":
            continue
        name = r["image"]
        rule = train[name]
        if (r["split"]!="train" or rule["class"]!="Cyst" or rule["group_id"]!=r["group_id"]
                or rule["is_duplicate_excluded"]!="false" or cached[name]["label"]!="Cyst"):
            raise ValueError(name)
        path = ROOT/"project_data"/name
        check(path,r["image_sha256"])
        check(ROOT/r["mask_path"],r["mask_sha256"])
        with Image.open(path) as im:
            image = im.convert("RGB")
        if sha256(f"RGB:{image.width}:{image.height}:".encode()+image.tobytes()).hexdigest()!=r["decoded_pixel_sha256"]:
            raise ValueError(name)
        file = CACHE/"train/Cyst"/(Path(name).stem+".npz")
        check(file,cached[name]["sha"])
        with np.load(file) as z, Image.open(ROOT/r["mask_path"]) as mask:
            if not np.array_equal(z["truth"],mask):
                raise ValueError(name)
            yield name,linked[name],"original" if linked[name] in blocked else "transfer",image,z["truth"],z["old"]


def development():
    for r,image,y,a,_ in validation():
        if r["label"]=="Cyst":
            yield r["image"],r["group"],"val",image,y,a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = yaml.safe_load((ROOT/"configs/config.yaml").read_text())
    sha = read(ROOT/"outputs/gpu/cuda_probe.json")["sha256"]
    if cfg["segmentation"]["checkpoint_sha256"]!=sha["segmenter"]:
        raise ValueError("E0 changed")
    model = load_segmenter(ROOT,cfg["segmentation"],classifier_sha256=sha["classifier"])
    folder = OUT/("val" if args.validation else "train")
    folder.mkdir(exist_ok=True,parents=True)
    for i,(name,g,part,image,y,a) in enumerate(development() if args.validation else training(),1):
        path = folder/(Path(name).stem+".npz")
        if not path.exists():
            flip = np.asarray(predict_mask(ImageOps.mirror(image),model,category="Cyst"))[:,::-1]
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp,old=a==1,mirror=flip==1,truth=y==1,image=name,group=g,
                                part=part,checkpoint=sha["segmenter"])
            temp.replace(path)
        if i%20==0:
            print(i,flush=True)


if __name__=="__main__":
    main()
