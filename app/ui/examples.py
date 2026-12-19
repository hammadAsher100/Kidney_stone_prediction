"""Present archived test examples once real segmentation artifacts exist."""

from pathlib import Path

import streamlit as st

from .components import heading
from .context import Context, csv_rows

EMPTY = "Test examples are not available yet. Approved segmentation results and explanations are required."


def example_key(row: dict[str, str]) -> tuple[bool, str]:
    """Prioritize documented failures, then retain deterministic order."""
    outcome = (row.get("mask_outcome") or "").strip().casefold()
    failed = (row.get("failure") or "").strip().casefold() in {"true", "yes", "1"} or outcome in {
        "misses part", "adds extra pixels", "empty mask", "failure",
    }
    return (not failed, row["relative_path"])


def render(ctx: Context) -> None:
    from .validation_gallery import render as gallery
    gallery(ctx)


def _legacy_archive(ctx: Context) -> None:
    heading("Held-out cases", "Test examples", "Review the saved predictions and reference outlines.")
    explanations = csv_rows(ctx.artifact("explanations"))
    try:
        metrics = ctx.segmentation_report()
    except ValueError as error:
        st.warning(str(error))
        return
    figure = (ctx.workspace / ctx.segmentation["examples_figure"] if ctx.segmentation.get("examples_figure")
              else ctx.artifact("figures") / "segmentation_examples.png")
    if (metrics.get("dataset") == "real"
            and metrics.get("classifier_checkpoint_sha256") == ctx.settings["checkpoint_sha256"]
            and ctx.segmentation["checkpoint_sha256"] in (None, metrics.get("checkpoint_sha256"))
            and figure.is_file() and explanations and "predicted class" in explanations[0]):
        if metrics.get("use_ai_masks_without_review"):
            st.caption("Reference outlines are AI-generated and have no human review.")
        st.image(str(figure), width="stretch")
        st.dataframe(explanations, hide_index=True, width="stretch")
        return
    saved = {r["relative_path"]: r for r in csv_rows(ctx.model_dir / "test_predictions.csv")
             if r["checkpoint_sha256"] == ctx.settings["checkpoint_sha256"]}
    test = {r["relative_path"]: r["class"] for r in ctx.retained_test()}
    images = []
    for row in explanations:
        path = row.get("relative_path") or row.get("image_path") or ""
        if path not in test or path not in saved:
            continue
        paths = [("Original CT", ctx.data / path)]
        if test[path] != "Normal":
            for label, key in (("Student-marked mask", "student_mask_path"),
                               ("Model mask", "model_mask_path"), ("Highlighted image", "highlighted_path")):
                if row.get(key):
                    paths.append((label, ctx.workspace / row[key]))
            if len(paths) != 4:
                continue
        if all(file.is_file() for _, file in paths):
            images.append((dict(row, relative_path=path), paths))
    if not any(len(paths) == 4 for _, paths in images):
        st.info(EMPTY)
        return
    images.sort(key=lambda item: example_key(item[0]))
    first_by_class = {}
    for item in images:
        first_by_class.setdefault(test[item[0]["relative_path"]], item)
    chosen = list(first_by_class.values())
    for item in images:
        if len(chosen) >= 5:
            break
        if item not in chosen:
            chosen.append(item)
    if len(chosen) < 5 or len(first_by_class) < 4:
        st.info("The archive currently contains fewer than five viewable examples or fewer than four classes.")
    for row, paths in sorted(chosen, key=lambda item: example_key(item[0])):
        path = row["relative_path"]
        prediction = saved[path]
        with st.container(border=True, key=f"card_example_{Path(path).stem}"):
            st.subheader(Path(path).name)
            st.caption(f"Dataset label · {test[path]}  |  Saved prediction · {prediction['predicted_label']}")
            if not example_key(row)[0]:
                st.warning("Saved failure case")
            for col, (label, file) in zip(st.columns(len(paths)), paths):
                col.image(str(file), caption=label, width="stretch")
            if test[path] != "Normal":
                st.write(f"Dice · {row.get('dice') or 'Pending'}  |  IoU · {row.get('iou') or 'Pending'}")
            st.write("Why")
            st.text(row.get("Why", "").strip() or "Pending")
