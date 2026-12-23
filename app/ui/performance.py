"""Show classification results and the currently routed specialist models."""
import json

import plotly.graph_objects as go
import streamlit as st

from .components import heading
from .context import Context


def render(ctx: Context) -> None:
    heading("Evaluation", "Model performance", "Classifier and class-specific segmentation model results.")
    metrics = json.loads((ctx.workspace / "app/assets/runtime/classifier/test_metrics.json").read_text(encoding="utf8"))
    with st.container(border=True):
        st.subheader("Classification model · ResNet18")
        st.caption("Existing classifier checkpoint; unchanged in this training phase.")
        a, b = st.columns(2)
        a.metric("Classification accuracy", f"{metrics['accuracy']:.2%}")
        b.metric("Macro F1", f"{metrics['macro_f1']:.2%}")
        st.dataframe([{"Class": k, "Precision": v["precision"], "Recall": v["recall"],
                       "F1": v["f1"], "Support": v.get("image_count", v.get("support", 0))}
                      for k, v in metrics["per_class"].items()], hide_index=True, width="stretch")
        chart = go.Figure(go.Bar(x=[v["f1"] for v in metrics["per_class"].values()],
                                 y=list(metrics["per_class"]), orientation="h"))
        chart.update_layout(title="Per-class F1", xaxis_range=[0, 1], height=300)
        st.plotly_chart(chart, width="stretch")
        split_counts = json.loads((ctx.workspace / "app/assets/runtime/dataset_summary.json").read_text(encoding="utf8"))
        st.subheader("Classifier data split counts")
        st.caption("Unique source images assigned to each split. These are separate from the confusion-matrix counts below.")
        st.dataframe([{"Class": row["Class"], "Training images": row["Train"],
                       "Validation images": row["Val"], "Test images": row["Test"]}
                      for row in split_counts], hide_index=True, width="stretch")
        st.caption(f"Training split total: {sum(row['Train'] for row in split_counts):,} unique images. "
                   f"The frozen test matrix below covers {metrics['n_images']:,} test images.")
        st.subheader("Classification evaluation matrix · frozen test set")
        st.caption("Rows are the true test labels; columns are the model predictions.")
        class_names = list(metrics["per_class"])
        counts = metrics["confusion_matrix_rows_true_columns_pred"]
        matrix_view = st.radio("Matrix values", ("Image counts", "Row-normalized (%)"),
                               horizontal=True, key="classifier_matrix_view")
        if matrix_view == "Row-normalized (%)":
            values = [[100 * value / max(1, sum(row)) for value in row] for row in counts]
            cell_text = [[f"{value:.1f}%" for value in row] for row in values]
            colorbar_title = "Percent"
            hover_template = "True: %{y}<br>Predicted: %{x}<br>Share: %{z:.1f}%<extra></extra>"
        else:
            values = counts
            cell_text = [[str(value) for value in row] for row in counts]
            colorbar_title = "Images"
            hover_template = "True: %{y}<br>Predicted: %{x}<br>Images: %{z}<extra></extra>"
        matrix = go.Figure(go.Heatmap(
            z=values, x=class_names, y=class_names, text=cell_text, texttemplate="%{text}",
            colorscale="Blues", colorbar={"title": colorbar_title}, hovertemplate=hover_template,
        ))
        matrix.update_layout(
            xaxis_title="Predicted class", yaxis_title="True class", height=420,
            margin={"l": 100, "r": 20, "t": 20, "b": 70},
            yaxis={"autorange": "reversed", "scaleanchor": "x", "scaleratio": 1},
        )
        st.plotly_chart(matrix, width="stretch")

    manifest_path = ctx.workspace / "model/model_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    specialists = manifest["specialists"] if "specialists" in manifest else manifest
    with st.container(border=True):
        st.subheader("Segmentation specialists")
        st.caption("Scores are agreement with the training project’s automatic or source-derived masks. They are not independent medical verification.")
        rows = []
        for key, label in (("cyst", "Cyst"), ("tumor", "Tumor"), ("stone", "Stone")):
            item = specialists[key]
            val = item.get("validation", item.get("validation_metrics", {}))
            holdout = item.get("internal_holdout", {})
            rows.append({
                "Class": label,
                "Architecture": item["architecture"],
                "Initialization": item["init"],
                "Train sources": 250,
                "Online train views/epoch": 1000,
                "Validation n": 25,
                "Validation Dice": val.get("dice", val.get("val_dice")),
                "Validation IoU": val.get("iou", val.get("val_iou")),
                "Validation precision": val.get("precision", val.get("val_precision")),
                "Validation sensitivity": val.get("sensitivity", val.get("val_sensitivity")),
                "Internal holdout n": holdout.get("n"),
                "Holdout Dice": holdout.get("dice"),
                "Holdout IoU": holdout.get("iou"),
                "Holdout precision": holdout.get("precision"),
                "Holdout sensitivity": holdout.get("sensitivity"),
            })
        st.dataframe(rows, hide_index=True, width="stretch", column_config={
            field: st.column_config.NumberColumn(format="%.3f")
            for field in ("Validation Dice", "Validation IoU", "Validation precision", "Validation sensitivity",
                          "Holdout Dice", "Holdout IoU", "Holdout precision", "Holdout sensitivity")
        })
        st.caption("Each internal holdout has 25 abnormal images and was sampled by duplicate group from the prior frozen training split. It is not the original frozen test partition. Normal false positives were not measured on these abnormal-only holdouts.")
        st.caption("The classifier’s accuracy and F1 above are from its existing frozen test evaluation. Specialist Dice/IoU values are from the new group-disjoint training-derived validation and internal holdout cohorts; do not compare them as a single shared test set.")

    with st.expander("Inference routing and model settings"):
        st.dataframe([{"Predicted class": label,
                       "Deployed model": specialists[key]["architecture"],
                       "Checkpoint": specialists[key].get("deployment_checkpoint", specialists[key]["checkpoint"]),
                       "Threshold": (f"confidence {specialists[key]['validation_threshold']['conf']:.2f}; "
                                     f"NMS IoU {specialists[key]['validation_threshold']['iou']:.2f}"
                                     if key == "cyst" else f"probability {specialists[key]['threshold']:.2f}")}
                      for key, label in (("cyst", "Cyst"), ("tumor", "Tumor"), ("stone", "Stone"))],
                     hide_index=True, width="stretch")
        st.write("Normal predictions skip segmentation. Cyst uses YOLO11s-seg initialized from COCO. Tumor uses U-Net++ with an ImageNet-pretrained ResNet34 encoder. Stone uses the project ResNet18 U-Net with ImageNet-pretrained encoder weights.")
        st.subheader("Training parameters")
        training_rows = [{
            "Model": label,
            "Architecture": ("ResNet18 classifier" if key == "classifier" else specialists[key]["architecture"]),
            "Epochs completed": (manifest[key].get("training", {}).get("epochs") if key == "classifier"
                                 else specialists[key]["training"]["epochs_completed"]),
            "Epochs configured": (manifest[key].get("training", {}).get("epochs") if key == "classifier"
                                  else specialists[key]["training"].get("epochs_configured")),
            "Batch size": specialists[key]["training"].get("batch_size") if key != "classifier"
                          else manifest[key]["training"].get("batch_size"),
            "Input size": ("192 × 192" if key == "classifier" else
                           f"{specialists[key]['training'].get('imgsz', specialists[key]['training'].get('input_size'))} × "
                           f"{specialists[key]['training'].get('imgsz', specialists[key]['training'].get('input_size'))}"),
            "Optimizer": (manifest[key]["training"].get("optimizer") if key == "classifier"
                          else specialists[key]["training"].get("optimizer")),
            "Initial learning rate": (manifest[key]["training"].get("learning_rate_initial") if key == "classifier"
                                      else specialists[key]["training"].get("learning_rate_initial")),
            "Weight decay": (specialists[key]["training"].get("weight_decay") if key != "classifier" else None),
            "Loss": (specialists[key]["training"].get("loss") if key != "classifier" else "Cross-entropy"),
            "Seed": (manifest[key]["training"].get("seed") if key == "classifier"
                     else specialists[key]["training"].get("seed")),
        } for key, label in (("classifier", "Classifier"), ("cyst", "Cyst"),
                             ("tumor", "Tumor"), ("stone", "Stone"))]
        st.dataframe(training_rows, hide_index=True, width="stretch")
