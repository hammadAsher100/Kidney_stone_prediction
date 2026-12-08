"""Display archived model performance without running inference."""

import streamlit as st

from .components import heading, saved_figure
from .context import Context, json_data


def render(ctx: Context) -> None:
    heading("Evaluation", "Model performance", "Saved results from the selected checkpoint and held-out split.")
    model, figures = ctx.model_dir, ctx.artifact("figures")
    metrics = json_data(model / "test_metrics.json")
    if metrics:
        with st.container(border=True, key="card_classification"):
            st.subheader("Classification test results")
            st.metric("Macro-F1", f"{metrics['macro_f1']:.4f}")
            st.dataframe([{"Class": label, "Precision": m["precision"], "Recall": m["recall"],
                           "F1": m["f1"], "Support": m["image_count"]}
                          for label, m in metrics["per_class"].items()], hide_index=True, width="stretch")
    else:
        st.info("Classification test results are not available yet.")
    left, right = st.columns(2, gap="medium")
    with left:
        saved_figure(ctx.artifact("class_counts_figure"), "Class counts", "Original dataset")
    with right:
        saved_figure(figures / f"{model.name}_confusion_matrix.png", "Confusion matrix", "Test labels and predictions")
    saved_figure(figures / f"{model.name}_loss_accuracy.png", "Learning curves", "Training and validation loss and accuracy")
    with st.container(border=True, key="card_segmentation"):
        st.subheader("Segmentation test results")
        try:
            segmentation = ctx.segmentation_report()
        except ValueError as error:
            st.warning(str(error))
            segmentation = {}
        if segmentation.get("use_ai_masks_without_review"):
            st.caption("Dice and IoU measure agreement with AI-generated reference masks without human review.")
        scores = segmentation.get("per_class", {})
        if scores:
            st.dataframe([{"Class": label, "Dice": m.get("dice"), "IoU": m.get("iou")} for label, m in scores.items()],
                         hide_index=True, width="stretch")
        else:
            st.info("Per-class Dice and IoU are not available yet.")
        average = segmentation.get("average", {})
        for key, label in (("dice", "Average Dice"), ("iou", "Average IoU")):
            value = average.get(key)
            st.write(f"{label} · {value:.4f}" if value is not None else f"{label} · Not available yet.")
        for key, label in (("false_abnormal_images", "Normal test images with abnormal pixels"),
                           ("false_abnormal_pixels", "False abnormal pixels on Normal test images")):
            st.write(f"{label} · {segmentation.get(key, 'Not available yet.')}")
