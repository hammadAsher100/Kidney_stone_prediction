"""Show the dataset splits, active model pipeline, and mask provenance."""

import json

import streamlit as st

from .components import heading, legend
from .context import Context, json_data


def _specialist_metrics(model: dict, kind: str) -> tuple[dict, dict]:
    validation = model.get("validation_metrics", model.get("validation", {}))
    if kind != "cyst" and "val_dice" in validation:
        validation = {
            "dice": validation["val_dice"], "iou": validation["val_iou"],
            "precision": validation["val_precision"], "sensitivity": validation["val_sensitivity"],
        }
    return validation, model["internal_holdout"]


def render(ctx: Context) -> None:
    heading("Methods", "Dataset and method", "Dataset composition, annotation format, model training and inference routing.")
    manifest = json.loads((ctx.workspace / "model/model_manifest.json").read_text(encoding="utf8"))
    source_rows = json_data(ctx.workspace / "app/assets/runtime/dataset_summary.json")

    with st.container(border=True, key="card_classifier_dataset"):
        st.subheader("Classification dataset")
        st.caption("Original project image split used by the unchanged four-class classifier. Counts are unique source images after the recorded split and exclusions.")
        st.dataframe(source_rows, hide_index=True, width="stretch")
        totals = {
            split: sum(int(row[split]) for row in source_rows)
            for split in ("Train", "Val", "Test")
        }
        st.caption(f"Totals · train {totals['Train']:,} · validation {totals['Val']:,} · test {totals['Test']:,} images. The classifier test results are displayed on the Evaluation page.")

    with st.container(border=True, key="card_specialist_dataset"):
        st.subheader("Segmentation specialist cohort")
        cohort = manifest["training_split"]
        split_counts = cohort["per_abnormal_class"]
        rows = []
        for key, label in (("cyst", "Cyst"), ("tumor", "Tumor"), ("stone", "Stone")):
            item = manifest[key]
            validation, holdout = _specialist_metrics(item, key)
            rows.append({
                "Class": label,
                "Unique train images": split_counts["train"],
                "Validation images": split_counts["validation"],
                "Internal holdout images": split_counts["internal_holdout"],
                "Augmented train views/epoch": cohort["online_augmented_views_per_training_class_per_epoch"],
                "Validation Dice": validation["dice"],
                "Holdout Dice": holdout["dice"],
            })
        st.dataframe(rows, hide_index=True, width="stretch", column_config={
            "Validation Dice": st.column_config.NumberColumn(format="%.4f"),
            "Holdout Dice": st.column_config.NumberColumn(format="%.4f"),
        })
        st.caption("The 25-image internal holdout per class was sampled by filename-derived duplicate group from images assigned to train in the prior frozen split. It is not the original frozen test partition. The views created by online augmentation are repeated transformations, not new unique annotated images.")
        st.caption("This specialist cohort contains 250 unique training images per abnormal class. Normal negative slices were not included in these three specialist training bundles.")

    with st.container(border=True, key="card_model_method"):
        st.subheader("Model architecture and training")
        classifier = manifest["classifier"]
        classifier_train = classifier["training"]
        model_rows = [{
            "Model": "Classifier",
            "Architecture": classifier["architecture"],
            "Initialization": "Existing production checkpoint; retained unchanged",
            "Input": f"{classifier_train['input_size']} × {classifier_train['input_size']} RGB",
            "Optimizer": classifier_train["optimizer"],
            "Batch": classifier_train["batch_size"],
            "Epochs": f"{classifier_train['epochs']} completed",
            "Seed": classifier_train["seed"],
        }]
        for key, label in (("cyst", "Cyst specialist"), ("tumor", "Tumor specialist"), ("stone", "Stone specialist")):
            item = manifest[key]
            training = item["training"]
            side = training.get("imgsz", training.get("input_size"))
            model_rows.append({
                "Model": label,
                "Architecture": item["architecture"],
                "Initialization": item["init"],
                "Input": f"{side} × {side}",
                "Optimizer": training["optimizer"],
                "Batch": training["batch_size"],
                "Epochs": f"{training['epochs_completed']} completed / {training['epochs_configured']} configured",
                "Seed": training["seed"],
            })
        st.dataframe(model_rows, hide_index=True, width="stretch")
        st.write("The classifier predicts Normal, Cyst, Tumor or Stone. Normal predictions skip segmentation. Each abnormal prediction is sent to its matching binary specialist. Binary outputs are restored to source image dimensions and encoded as background 0, Cyst 1, Tumor 2 or Stone 3.")
        st.write("Cyst inference uses confidence 0.25 and NMS IoU 0.70. Tumor and Stone use sigmoid probability threshold 0.50. An empty model output stays empty; the app does not create an estimated replacement region.")
        legend(ctx.settings["colors"], normal=True)
    with st.expander("Annotation and mask provenance"):
        st.write("The segmentation cohort uses existing project annotation artifacts and source-derived masks. LabelMe polygons are retained where available; the training pipeline consumes raster masks directly, and the Cyst YOLO dataset is exported in polygon-label format. The app emits class-indexed PNG masks and color overlays.")
        st.warning("Segmentation references include automatic or source-derived masks and have not been independently medically verified. The reported Dice and IoU values measure agreement with these references, not clinical accuracy.")
        st.write("The source split does not provide verified patient identifiers. Duplicate-group separation was used for this specialist experiment, but patient-level independence cannot be established across the historical project splits.")
