"""Hash-bound, validation-only replay inputs for localization experiments."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/localization_study"
CACHE = ROOT / "outputs/final_research"
NAMES = ("Normal", "Cyst", "Tumor", "Stone")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def check(p, expected):
    if sha256(p.read_bytes()).hexdigest() != expected:
        raise ValueError(p)


def validation():
    ref = read(ROOT/"outputs/gpu/cuda_probe.json")["sha256"]
    split = ROOT/"project_data/metadata/splits.csv"
    check(split, ref["split"])
    with split.open(encoding="utf-8-sig") as stream:
        valid = {r["relative_path"]:r for r in csv.DictReader(stream) if r["split"]=="val"}
    with ZipFile(ROOT/"outputs/gpu/kidney_gpu.zip") as z:
        data = z.read("package.json")
    if sha256(data).hexdigest()!=ref["package_manifest"]:
        raise ValueError("Unexpected dataset")
    package = json.loads(data)
    expected = {s["item"]["image"]:s["mask"] for s in package["samples"] if s["item"]["split"]=="val"}
    rows = read(CACHE/"val.json")
    if len(rows)!=79 or set(expected)!={r["image"] for r in rows}:
        raise ValueError("Frozen cohort mismatch")
    OUT.mkdir(exist_ok=True)
    for row in rows:
        name = row["image"]
        rule = valid[name]
        if rule["class"]!=row["category"] or rule["group_id"]!=row["group"]:
            raise ValueError(name)
        image = "project_data/"+name
        mask = expected[name]
        for p in (image,mask):
            check(ROOT/p, package["files"][p])
        path = CACHE/"val"/rule["class"]/(Path(name).stem+".npz")
        check(path,row["sha"])
        with np.load(path) as saved, Image.open(ROOT/mask) as reference:
            truth, old, new = (saved[k] for k in ("truth","old","new"))
            if not np.array_equal(reference,truth):
                raise ValueError(name)
        with Image.open(ROOT/image) as im:
            yield row, im.convert("RGB"), truth, old, new
