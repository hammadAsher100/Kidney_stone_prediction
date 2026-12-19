"""Native connected boxes and a group-separated training index for Cyst detection."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.model_selection import GroupKFold

if __package__:
    from .localization_cases import ROOT,CACHE,read,check
    from .localization_filter import grouped
else:
    from localization_cases import ROOT,CACHE,read,check
    from localization_filter import grouped

OUT = ROOT/"outputs/cyst_regions"


def boxes(mask):
    """Half-open pixel edges. Preserve one-pixel and diagonal components."""
    ids,n = ndi.label(mask,np.ones((3,3)))
    return np.array([[x.start,y.start,x.stop,y.stop] for y,x in ndi.find_objects(ids)],
                    dtype=int).reshape(n,4)


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def training():
    base = ROOT/"outputs/balanced_500"
    path = base/"balanced_500_manifest.csv"
    check(path,read(base/"balanced_500_verification_report.json")["manifest_sha256"])
    split = ROOT/"project_data/metadata/splits.csv"
    check(split,read(ROOT/"outputs/gpu/cuda_probe.json")["sha256"]["split"])
    frozen = {r["relative_path"]:r for r in rows(split) if r["split"]=="train"}
    records = rows(path)
    groups = grouped(records)
    original = {r["group_id"] for r in rows(ROOT/"project_data/metadata/annotation_set.csv")
                if r["split"]=="train" and r["cohort_round"]=="1"}
    blocked = {groups[r["image"]] for r in records if r["group_id"] in original}
    cache = {c["image"]:c for c in read(CACHE/"train.json")}
    seen,items = set(),[]
    for r in records:
        if r["class"]!="Cyst" or r["confidence_tier"]!="high":
            continue
        name = r["image"]
        rule = frozen[name]
        if (rule["class"]!="Cyst" or rule["group_id"]!=r["group_id"] or r["split"]!="train"
                or rule["is_duplicate_excluded"]!="false" or r["eligibility_status"]!="eligible_train_proxy"):
            raise ValueError(name)
        path = ROOT/"project_data"/name
        check(path,r["image_sha256"])
        check(ROOT/r["mask_path"],r["mask_sha256"])
        with Image.open(path) as im, Image.open(ROOT/r["mask_path"]) as mask:
            if im.size!=mask.size or im.size!=(int(r["mask_width"]),int(r["mask_height"])):
                raise ValueError(name)
            pixel = sha256(f"RGB:{im.width}:{im.height}:".encode()+im.convert("RGB").tobytes()).hexdigest()
            gray = np.asarray(im.convert("L"))
            y = np.asarray(mask)
        if pixel!=r["decoded_pixel_sha256"] or seen.intersection([pixel,r["image_sha256"]]):
            raise ValueError(name)
        seen.update([pixel,r["image_sha256"]])
        if y.max()!=1 or y.sum()!=int(r["foreground_pixels"]):
            raise ValueError(name)
        check(CACHE/cache[name]["file"],cache[name]["sha"])
        with np.load(CACHE/cache[name]["file"]) as data:
            if not np.array_equal(data["truth"],y) or cache[name]["label"]!="Cyst":
                raise ValueError(name)
        y = y==1
        ring = ndi.maximum_filter(y,11)&~y
        yy,xx = np.where(y)
        items.append(dict(name=name,mask=r["mask_path"],cache=cache[name]["file"],group=groups[name],
                     transfer=groups[name] not in blocked,source=r["annotation_method"],boxes=boxes(y).tolist(),
                     pixels=int(y.sum()),contrast=float(np.median(gray[y])-np.median(gray[ring])),
                     x=float(xx.mean()/y.shape[1]),y=float(yy.mean()/y.shape[0]),
                     boundary=float((y&~ndi.binary_erosion(y)).sum()/y.sum())))
    if len(items)!=200:
        raise ValueError("Unexpected Cyst cohort")
    links = [r["group"] for r in items]
    for fold,(_,indices) in enumerate(GroupKFold(4).split(items,groups=links)):
        for i in indices:
            items[i]["fold"]=fold
    return items


def load(r):
    with Image.open(ROOT/"project_data"/r["name"]) as im, np.load(CACHE/r["cache"]) as data:
        return np.array(im.convert("L")),data["truth"]==1,data["old"]==1


if __name__=="__main__":
    records = training()
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"index.json").write_text(json.dumps(records,indent=2))
    for key in sorted({r["source"] for r in records}):
        subset = [r for r in records if r["source"]==key]
        print(key,len(subset),len({r["group"] for r in subset}),sum(len(r["boxes"]) for r in subset),
              {k:round(float(np.median([r[k] for r in subset])),3)
               for k in ("pixels","contrast","boundary","x","y")})
