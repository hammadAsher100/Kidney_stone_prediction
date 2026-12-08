"""Summarize the dataset, preprocessing and annotation method."""

from collections import Counter

import streamlit as st

from src.kidney_ct.annotation_data import AI_MASK_BANNER
from src.kidney_ct.config import CLASSES
from .components import heading, legend
from .context import Context, csv_rows, json_data


def render(ctx: Context) -> None:
    heading("Methods", "Dataset and method", "Data coverage, model inputs, and limits of this student project.")
    metadata = ctx.data / "metadata"
    source = Counter(r["class"] for r in csv_rows(metadata / "copy_manifest.csv"))
    retained = Counter((r["class"], r["split"]) for r in csv_rows(metadata / "splits.csv")
                       if r["is_duplicate_excluded"] == "false" and r.get("exclusion_reason", "none") == "none")
    with st.container(border=True, key="card_dataset"):
        st.subheader("Dataset and split")
        if source and retained:
            st.dataframe([{"Class": name, "Original": source[name], **{s.title(): retained[name, s]
                                                                        for s in ("train", "val", "test")}}
                          for name in CLASSES], hide_index=True, width="stretch")
            for split, caption in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
                st.write(f"{caption} · {sum(retained[name, split] for name in CLASSES):,}")
        else:
            st.info("Dataset counts are not available yet.")
    with st.container(border=True, key="card_preprocess"):
        st.subheader("Model and preprocessing")
        config = json_data(ctx.model_dir / "training_config.json")
        prep = ctx.settings["preprocessing"]
        st.write("EXIF orientation correction and RGB conversion.")
        size = prep["image_size"]
        if prep.get("spatial_transform") == "letterbox":
            st.write(f"Bilinear resize preserving aspect ratio, then pad to {size} × {size} "
                     f"with intensity {prep['padding_value']}.")
        else:
            st.write(f"Bilinear short-side resize to {prep['resize_size']} and a {size} × {size} center crop.")
        st.write(f"Channel mean {prep['mean']} and standard deviation {prep['std']}.")
        if config:
            labels = {"architecture": "Architecture", "pretrained_weights_enum": "Weights",
                      "loss": "Loss", "optimizer": "Optimizer", "learning_rate_initial": "Learning rate",
                      "batch_size": "Batch size", "epochs_configured": "Epochs", "seed": "Seed"}
            st.dataframe([{"Setting": label, "Value": str(config[key])} for key, label in labels.items() if key in config],
                         hide_index=True, width="stretch")
        if not ctx.segmentation["checkpoint"]:
            st.info("Segmentation model not trained yet.")
        st.write("Segmentation uses letterbox geometry and returns masks to the original image grid.")
        legend(ctx.settings["colors"], normal=True)
    with st.container(border=True, key="card_annotations"):
        st.subheader("AI-assisted annotation")
        if ctx.segmentation.get("use_ai_masks_without_review"):
            st.caption(AI_MASK_BANNER)
            st.write("BiomedParse and SAM produced label proposals. The masks include AI-traced Stone foci and exclude explicit abstentions.")
        else:
            st.write("Humans draw bounding boxes, SAM proposes outlines, a person corrects them, and a different person checks the result.")
        rows = csv_rows(metadata / "annotation_log.csv")
        if rows:
            counts = Counter(row["status"] for row in rows)
            st.dataframe([{"Status": status, "Images": count} for status, count in sorted(counts.items())],
                         hide_index=True, width="stretch")
        provenance = Counter((r.get("mask_source") or "").casefold() for r in rows if r.get("status") == "approved")
        if provenance["own"] or provenance["received"]:
            st.write(f"Own masks · {provenance['own']}  |  Received masks · {provenance['received']}")
        else:
            st.caption("Own versus received mask counts are not available yet.")
        st.markdown("""
- The dataset has no patient IDs. Near-neighbor slices may cross splits.
- Outlines may be inaccurate where edges were hard to see.
""")
