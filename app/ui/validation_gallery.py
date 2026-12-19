"""Balanced gallery from the frozen development replay. No test archive access."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from .components import heading
from .context import csv_rows, json_data

from .sample_picker import CLASSES, select_cases, samples


def render(ctx):
    heading("Validation examples", "Compare CT samples",
            "Two slices per class. Switch views to compare the saved E0 predictions with unverified automatic references.")
    root = ctx.workspace/"outputs/final_research"
    probe = json_data(ctx.workspace/"outputs/gpu/cuda_probe.json").get("sha256",{})
    split = ctx.data/"metadata/splits.csv"
    try:
        if (probe.get("segmenter")!=ctx.segmentation["checkpoint_sha256"]
                or probe.get("classifier")!=ctx.settings["checkpoint_sha256"]
                or sha256(split.read_bytes()).hexdigest()!=probe.get("split")):
            raise ValueError("Replay mismatch")
        cases = select_cases(json.loads((root/"val.json").read_text()), csv_rows(split))
        if [r["image"] for r in cases]!=[r["image"] for r,_ in samples(ctx)]:
            raise ValueError("Gallery does not match the analyzer")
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
    if mode!="Original CT":
        st.caption("Amber outlines show predicted regions." if mode=="Prediction" else
                   "Teal outlines show automatic reference regions.")
    with st.container(key="ct_gallery"):
        render_grid(cases,images,mode)


def render_grid(cases,images,mode):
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
            with col.container(key=f"slice_{i}"):
                st.markdown(f"**{row['category']} · {i%2+1}**")
                st.image(ImageOps.pad(image,(480,400),color="black"),width="stretch")
                if mode=="Original CT":
                    st.caption(f"{image.width} × {image.height} px · {Path(row['image']).stem}")
                else:
                    count = int((mask>0).sum())
                    description = "reference" if mode=="Reference" else "predicted"
                    st.caption(f"{count:,} {description} pixels")
                    if mode=="Prediction":
                        st.caption(f"Model class · {row['label']}")
