"""Show classification results and the currently routed specialist models."""
import json

import plotly.graph_objects as go
import streamlit as st

from .components import heading
from .context import Context


def render(ctx: Context) -> None:
    heading("Evaluation", "Model performance", "Classifier and class-specific segmentation model results.")
    classifier_dir = ctx.workspace / "app/assets/runtime/classifier"
    split_metrics = {
        "Train": json.loads((classifier_dir / "train_metrics.json").read_text(encoding="utf8")),
        "Validation": json.loads((classifier_dir / "val_metrics.json").read_text(encoding="utf8")),
        "Test": json.loads((classifier_dir / "test_metrics.json").read_text(encoding="utf8")),
    }
    metrics = split_metrics["Test"]
    with st.container(border=True):
        st.subheader("Classification model · ResNet18")
        st.caption("Existing classifier checkpoint; unchanged in this training phase.")
        a, b = st.columns(2)
        a.metric("Classification accuracy", f"{metrics['accuracy']:.2%}")
        b.metric("Macro F1", f"{metrics['macro_f1']:.2%}")
        st.dataframe([{"Class": k, "Precision": v["precision"], "Recall": v["recall"],
                       "F1": v["f1"], "Support": v.get("image_count", v.get("support", 0))}
                      for k, v in metrics["per_class"].items()], hide_index=True, width="stretch")
        split_counts = json.loads((ctx.workspace / "app/assets/runtime/dataset_summary.json").read_text(encoding="utf8"))
        st.subheader("Classifier data split counts")
        st.caption("Unique source images assigned to each split. These are separate from the confusion-matrix counts below.")
        st.dataframe([{"Class": row["Class"], "Training images": row["Train"],
                       "Validation images": row["Val"], "Test images": row["Test"]}
                      for row in split_counts], hide_index=True, width="stretch")
        split_chart = go.Figure()
        for row in split_counts:
            rgb = ctx.settings["colors"][row["Class"]]
            split_chart.add_bar(name=row["Class"], x=["Train", "Validation", "Test"],
                                y=[row["Train"], row["Val"], row["Test"]],
                                marker_color=f"rgb({rgb[0]},{rgb[1]},{rgb[2]})",
                                visible=True, showlegend=True)
        split_chart.update_layout(title="Unique images in each classifier split", barmode="group",
                                  yaxis_title="Images", height=360,
                                  legend={"title": "Class", "itemclick": False, "itemdoubleclick": False})
        st.plotly_chart(split_chart, width="stretch")

        st.subheader("Classification confusion matrices")
        st.caption("Each matrix uses the same fixed classifier checkpoint. Training and validation were scored with deterministic, unaugmented preprocessing; the final test matrix is the previously recorded evaluation. Training scores are resubstitution results and should not be treated as held-out generalization performance.")
        matrix_view = st.radio("Matrix values", ("Image counts", "Row-normalized (%)"),
                               horizontal=True, key="classifier_matrix_view")
        matrix_tabs = st.tabs([f"{name} · {values['n_images']:,} images"
                               for name, values in split_metrics.items()])
        for tab, (name, values_for_split) in zip(matrix_tabs, split_metrics.items(), strict=True):
            with tab:
                class_names = list(values_for_split["per_class"])
                counts = values_for_split["confusion_matrix_rows_true_columns_pred"]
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
                    title=f"{name} confusion matrix", xaxis_title="Predicted class",
                    yaxis_title="True class", height=420, margin={"l": 100, "r": 20, "t": 50, "b": 70},
                    yaxis={"autorange": "reversed", "scaleanchor": "x", "scaleratio": 1},
                )
                st.plotly_chart(matrix, width="stretch")

        st.subheader("Classifier metric comparisons")
        macro_names = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
        macro_chart = go.Figure()
        for metric_name in macro_names:
            macro_chart.add_bar(name=metric_name.replace("macro_", "").replace("_", " ").title(),
                                x=list(split_metrics), y=[split_metrics[name][metric_name]
                                                          for name in split_metrics])
        macro_chart.update_layout(title="Overall metrics by split", barmode="group", yaxis_range=[0, 1],
                                  yaxis_title="Score", height=360, legend_title="Metric")
        st.plotly_chart(macro_chart, width="stretch")

        class_names = list(metrics["per_class"])
        f1_chart = go.Figure()
        for name, values_for_split in split_metrics.items():
            f1_chart.add_bar(name=name, x=class_names,
                             y=[values_for_split["per_class"][class_name]["f1"] for class_name in class_names])
        f1_chart.update_layout(title="Per-class F1 by split", barmode="group", yaxis_range=[0, 1],
                               yaxis_title="F1 score", height=360, legend_title="Split")
        st.plotly_chart(f1_chart, width="stretch")

        validation_roc = split_metrics["Validation"].get("roc_by_class", {})
        if validation_roc:
            roc_chart = go.Figure()
            for class_name, curve in validation_roc.items():
                if curve.get("auc") is not None:
                    roc_chart.add_scatter(x=curve["fpr"], y=curve["tpr"], mode="lines",
                                          name=f"{class_name} (AUC {curve['auc']:.3f})")
            roc_chart.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                                  line={"dash": "dash", "color": "gray"})
            roc_chart.update_layout(title="Validation ROC curves · one-vs-rest", xaxis_title="False positive rate",
                                    yaxis_title="True positive rate", xaxis_range=[0, 1], yaxis_range=[0, 1],
                                    height=420, legend_title="Class")
            st.plotly_chart(roc_chart, width="stretch")
            st.caption(f"Validation macro ROC-AUC: {split_metrics['Validation']['roc_auc_ovr_macro']:.3f}. "
                       "Test ROC-AUC is not shown because the saved final-test record contains hard labels only; the test set was not rerun.")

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
                "Train sources": item.get("training", {}).get("effective_train_images", 250),
                "Online train views/epoch": item.get("training", {}).get("online_views_per_epoch", 1000),
                "Validation n": val.get("n", item.get("validation_cohort", 25)),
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
        st.caption("Internal holdouts are group-sampled from the prior frozen training split and are not the original frozen test partition. The refreshed Cyst cohort uses 24 validation images after excluding one unreviewed empty annotation; its internal holdout has 25 images. Normal false positives were not measured on these abnormal-only holdouts.")
        st.caption("The classifier’s accuracy and F1 above are from its existing frozen test evaluation. Specialist Dice/IoU values measure agreement with the listed automatic or supplied source annotations, not independent medical verification.")
        cyst_comparison = specialists.get("cyst", {}).get("comparison_v5")
        if cyst_comparison:
            st.subheader("Cyst refresh · paired checkpoint comparison")
            st.caption("Both checkpoints used the same refreshed LabelMe references and fixed decoder settings. These supplied polygons have not been independently medically verified.")
            comparison_rows = []
            for cohort_name, key in (("Validation", "validation"), ("Internal holdout", "internal_holdout")):
                block = cyst_comparison[key]
                for checkpoint_name, scores in (("Previous checkpoint", block["baseline"]),
                                                ("Refreshed checkpoint", block["candidate"])):
                    comparison_rows.append({
                        "Cohort": cohort_name,
                        "Checkpoint": checkpoint_name,
                        "Images": scores["n_images"],
                        "Dice": scores["dice"],
                        "IoU": scores["iou"],
                        "Precision": scores["precision"],
                        "Sensitivity": scores["sensitivity"],
                        "False-positive pixels": scores["total_false_positive_pixels"],
                    })
            st.dataframe(comparison_rows, hide_index=True, width="stretch", column_config={
                key: st.column_config.NumberColumn(format="%.3f")
                for key in ("Dice", "IoU", "Precision", "Sensitivity")
            })
            ci = cyst_comparison["validation_group_bootstrap"]
            st.caption(f"Validation paired group-bootstrap Dice difference: {ci['mean_dice_delta_candidate_minus_baseline']:.3f} "
                       f"(95% interval {ci['group_bootstrap_95pct_low']:.3f} to {ci['group_bootstrap_95pct_high']:.3f}; "
                       f"{ci['groups']} groups, {ci['resamples']:,} resamples). The holdout was reported after selection and was not tuned.")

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
