"""Show recorded classification and segmentation metrics."""
from pathlib import Path
import json

import plotly.graph_objects as go
import streamlit as st

from .components import heading
from .context import Context


def render(ctx: Context) -> None:
    heading("Evaluation", "Model performance", "Recorded classification and segmentation results.")
    metrics = json.loads((ctx.model_dir / "test_metrics.json").read_text(encoding="utf8"))
    with st.container(border=True):
        st.subheader("Classification test results")
        a, b = st.columns(2)
        a.metric("Classification accuracy", f"{metrics['accuracy']:.2%}")
        b.metric("Macro F1", f"{metrics['macro_f1']:.2%}")
        st.dataframe([{"Class": k, "Precision": v["precision"], "Recall": v["recall"],
                       "F1": v["f1"], "Support": v.get("image_count", v.get("support", 0))}
                      for k,v in metrics["per_class"].items()], hide_index=True, width="stretch")
        chart = go.Figure(go.Bar(x=[v["f1"] for v in metrics["per_class"].values()],
                                  y=list(metrics["per_class"]), orientation="h"))
        chart.update_layout(title="Per-class F1", xaxis_range=[0,1], height=300)
        st.plotly_chart(chart, width="stretch")
    path = ctx.workspace / "app/assets/runtime/segmentation_metrics.json"
    replay = json.loads(path.read_text(encoding="utf8"))
    if replay["checkpoint"] == ctx.segmentation["checkpoint_sha256"]:
        with st.container(border=True):
            st.subheader("Segmentation performance")
            st.caption("Validation overlap with AI-generated reference masks.")
            average = replay["deployed"]["average"]
            a, b = st.columns(2)
            a.metric("Mean Dice", f"{average['dice']:.2%}")
            b.metric("Mean IoU", f"{average['iou']:.2%}")
            st.dataframe([{"Class": k, "Dice": v["dice"], "IoU": v["iou"]}
                          for k,v in replay["deployed"]["per_class"].items()],
                         hide_index=True, width="stretch")
    stone_path = ctx.workspace / "app/assets/runtime/stone/model_card.json"
    if stone_path.is_file():
        stone = json.loads(stone_path.read_text(encoding="utf8"))["validation"]
        with st.container(border=True):
            st.subheader("Stone specialist validation")
            st.caption("131 KSSD-matched validation positives; references are external and unverified here.")
            left, right = st.columns(2)
            left.metric("Mean positive Dice", f"{stone['mean_positive_dice']:.2%}")
            right.metric("Mean IoU", f"{stone['mean_positive_iou']:.2%}")
            st.dataframe([
                {"Measure": "Pixel precision", "Value": f"{stone['pixel_precision']:.2%}"},
                {"Measure": "Stone sensitivity", "Value": f"{stone['stone_sensitivity']:.2%}"},
                {"Measure": "False-positive pixels on Normal", "Value": str(stone["normal_false_positive_pixels"])},
                {"Measure": "False-positive components", "Value": str(stone["false_positive_components"])},
            ], hide_index=True, width="stretch")
