"""Balanced gallery from the frozen development replay. No test archive access."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from .components import heading
from .context import csv_rows, json_data

CLASSES = ("Normal", "Cyst", "Tumor", "Stone")


def select_cases(rows, split):
    valid = {r["relative_path"]:r for r in split if r["split"]=="val" and r["is_duplicate_excluded"]=="false"}
    selected = []
    for label in CLASSES:
        groups = set()
        for row in sorted(rows,key=lambda r:r["image"]):
            item = valid.get(row["image"])
            if (not item or item["class"]!=label or row["category"]!=label
                    or row["group"]!=item["group_id"] or row["group"] in groups):
                continue
            groups.add(row["group"])
            selected.append(row)
            if len(groups)==2:
                break
        if len(groups)!=2:
            raise ValueError("Two verified validation groups are needed per class.")
    return selected


def render(ctx):
    heading("Development subset", "Test examples", "Two validation slices per class. The test archive remains sealed.")
    st.subheader("Validation examples")
    st.caption("Predictions come from the saved E0 replay. Automated reference contours are unverified.")
    root = ctx.workspace/"outputs/final_research"
    probe = json_data(ctx.workspace/"outputs/gpu/cuda_probe.json").get("sha256",{})
    split = ctx.data/"metadata/splits.csv"
    try:
        if (probe.get("segmenter")!=ctx.segmentation["checkpoint_sha256"]
                or probe.get("classifier")!=ctx.settings["checkpoint_sha256"]
                or sha256(split.read_bytes()).hexdigest()!=probe.get("split")):
            raise ValueError("Replay mismatch")
        cases = select_cases(json.loads((root/"val.json").read_text()), csv_rows(split))
        images = []
        for row in cases:
            path = root/"val"/row["category"]/(Path(row["image"]).stem+".npz")
            if sha256(path.read_bytes()).hexdigest()!=row["sha"]:
                raise ValueError("Changed mask")
            with Image.open(ctx.data/row["image"]) as source, np.load(path) as masks:
                image = source.convert("RGB")
                if masks["old"].shape!=image.size[::-1] or masks["truth"].shape!=image.size[::-1]:
                    raise ValueError("Geometry mismatch")
                images.append((image, masks["old"], masks["truth"]))
    except (KeyError, OSError, ValueError):
        st.info("The verified validation gallery is unavailable. Rebuild the local replay.")
        return
    mode = st.radio("View", ["Original CT","Prediction","Reference"], horizontal=True)
    for start in (0,4):
        for i,col in enumerate(st.columns(4), start):
            row = cases[i]
            image, pred, truth = images[i]
            mask = truth if mode=="Reference" else pred
            if mode!="Original CT":
                from scipy.ndimage import binary_erosion
                pixels = np.array(image)
                region = mask>0
                pixels[region & ~binary_erosion(region,iterations=2)] = (
                    (48,232,191) if mode=="Reference" else (255,179,63))
                image = Image.fromarray(pixels)
            with col.container(border=True):
                st.markdown(f"**{row['category']} · {i%2+1}**")
                st.image(ImageOps.pad(image,(480,400),color="black"),width="stretch")
                st.caption(f"Predicted {row['label']} · {int((mask>0).sum()):,} "
                           f"{'reference' if mode=='Reference' else 'predicted'} pixels")
                st.caption(Path(row["image"]).name)
