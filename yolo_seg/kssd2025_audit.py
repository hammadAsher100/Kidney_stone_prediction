"""Audit exact KSSD2025 image matches against eligible training-only CT images."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
from PIL import Image

from common import file_sha256, write_json
from convert_labelme_to_yolo import read_manifest


def decoded_rgb_hash(content: bytes) -> tuple[str, tuple[int, int]]:
    with Image.open(io.BytesIO(content)) as image:
        image.load()
        rgb=image.convert("RGB")
        width,height=rgb.size
        digest=hashlib.sha256(f"{width}x{height}:RGB:".encode())
        digest.update(rgb.tobytes())
        return digest.hexdigest(),(width,height)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--project-data",type=Path,default=Path("project_data"))
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        parser.error("Output must be a new directory")
    split_path=args.project_data/"metadata/splits.csv"
    frozen=read_manifest(split_path,True)
    train_by_hash=defaultdict(list)
    for relative,meta in frozen.items():
        if (meta["split"]!="train" or meta["class"]!="Stone"
                or meta.get("is_duplicate_excluded","false").casefold()=="true"
                or meta.get("exclusion_reason","none") not in ("none","")):
            continue
        path=args.project_data/"images"/relative
        with Image.open(path) as im:
            im.load(); rgb=im.convert("RGB")
            width,height=rgb.size
            h=hashlib.sha256(f"{width}x{height}:RGB:".encode())
            h.update(rgb.tobytes())
        train_by_hash[h.hexdigest()].append({"source":"images/"+relative,
            "group_id":meta["group_id"],"path":str(path)})
    with zipfile.ZipFile(args.archive) as archive:
        names=set(archive.namelist())
        pairs=[]
        for name in sorted(names):
            path=PurePosixPath(name)
            if path.parts[:2]!=("data","image") or path.suffix.casefold()!=".tif":
                continue
            mask=f"data/label/{path.name}"
            if mask not in names:
                raise ValueError(f"Missing paired mask for {name}")
            pairs.append((name,mask))
        if len(pairs)!=838:
            raise ValueError(f"Expected 838 image/mask pairs, found {len(pairs)}")
        records=[]
        for image_name,mask_name in pairs:
            image_bytes=archive.read(image_name)
            pixel_hash,shape=decoded_rgb_hash(image_bytes)
            matches=train_by_hash.get(pixel_hash,[])
            mask_bytes=archive.read(mask_name)
            with Image.open(io.BytesIO(mask_bytes)) as image:
                image.load(); mask=np.asarray(image.convert("L")).copy()
            if mask.shape!=(shape[1],shape[0]):
                raise ValueError(f"Mask/image dimensions differ: {image_name}")
            binary=mask>0
            area=int(binary.sum())
            records.append({"kssd_image":image_name,"kssd_mask":mask_name,
                "pixel_sha256":pixel_hash,"width":shape[0],"height":shape[1],
                "mask_sha256":hashlib.sha256(mask_bytes).hexdigest(),"mask_pixels":area,
                "exact_train_matches":len(matches),
                "source":matches[0]["source"] if len(matches)==1 else "",
                "group_id":matches[0]["group_id"] if len(matches)==1 else "",
                "match_status":"unique_training_match" if len(matches)==1 else
                    ("ambiguous_duplicate_match" if len(matches)>1 else "no_eligible_training_match")})
    args.out.mkdir(parents=True)
    with (args.out/"kssd2025_exact_matches.csv").open("w",encoding="utf-8",newline="") as stream:
        fields=list(records[0])
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows(records)
    status=Counter(r["match_status"] for r in records)
    unique=[r for r in records if r["match_status"]=="unique_training_match"]
    report={"source":"KSSD2025 Kaggle dataset, version 1",
            "archive_sha256":file_sha256(args.archive),"split_sha256":file_sha256(split_path),
            "pairs":len(records),"match_status":dict(status),"unique_training_matches":len(unique),
            "area_pixels":{"minimum":min((r["mask_pixels"] for r in unique),default=None),
                           "median":float(np.median([r["mask_pixels"] for r in unique])) if unique else None,
                           "maximum":max((r["mask_pixels"] for r in unique),default=None)},
            "sealed_test_images_or_annotations_opened":False,
            "medical_verification_by_this_tool":False,
            "note":"Exact decoded RGB image hash only. No non-exact match is promoted."}
    write_json(args.out/"kssd2025_audit.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__": main()
