"""Summarize the dataset, preprocessing and annotation method."""

from collections import Counter

import streamlit as st

from src.kidney_ct.config import CLASSES
from .components import heading, legend
from .context import Context, csv_rows, json_data


def render(ctx: Context) -> None:
    heading("Methods", "Dataset and method", "Dataset composition, preprocessing and model configuration.")
    summary = json_data(ctx.workspace / "app/assets/runtime/dataset_summary.json")
    with st.container(border=True, key="card_dataset"):
        st.subheader("Dataset and split")
        st.dataframe(summary, hide_index=True, width="stretch")
        st.caption("Retained split counts after duplicate exclusions.")
    with st.container(border=True, key="card_preprocess"):
        st.subheader("Model and preprocessing")
        config = json_data(ctx.workspace / "app/assets/runtime/classifier/training_config.json")
        prep = ctx.settings["preprocessing"]
        st.write("EXIF orientation correction and RGB conversion.")
        size = prep["image_size"]
        if prep.get("spatial_transform") == "letterbox":
            st.write(f"Bilinear resize preserving aspect ratio, then pad to {size} x {size} "
                     f"with intensity {prep['padding_value']}.")
        else:
            st.write(f"Bilinear short-side resize to {prep['resize_size']} and a {size} x {size} center crop.")
        st.write(f"Channel mean {prep['mean']} and standard deviation {prep['std']}.")
        if config:
            labels = {"architecture": "Architecture", "pretrained_weights_enum": "Weights",
                      "loss": "Loss", "optimizer": "Optimizer", "learning_rate_initial": "Learning rate",
                      "batch_size": "Batch size", "epochs_configured": "Epochs", "seed": "Seed"}
            st.dataframe([{"Setting": label, "Value": str(config[key])} for key, label in labels.items() if key in config],
                         hide_index=True, width="stretch")
        st.write("The classifier routes Cyst, Tumor and Stone predictions to separate binary segmentation specialists. Normal predictions skip segmentation. Specialist outputs are restored to the uploaded image dimensions.")
        st.dataframe([{"Class": name, "Architecture": ctx.segmentation["specialists"][key]["architecture"],
                       "Weights": ctx.segmentation["specialists"][key].get("init", ""),
                       "Input": "640 px YOLO" if key == "cyst" else f"{ctx.segmentation['specialists'][key]['size']} x {ctx.segmentation['specialists'][key]['size']}"}
                      for key, name in (("cyst", "Cyst"), ("tumor", "Tumor"), ("stone", "Stone"))],
                     hide_index=True, width="stretch")
        legend(ctx.settings["colors"], normal=True)
    with st.expander("Annotation methodology"):
        if ctx.segmentation.get("train_on_unreviewed_masks"):
            st.write("Segmentation targets were generated with AI-assisted annotation methods.")
        else:
            st.write("Annotation provenance is recorded in the dataset metadata.")
