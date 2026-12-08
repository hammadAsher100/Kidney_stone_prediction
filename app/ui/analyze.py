"""Render automatic inference and its factual explanation."""

from hashlib import sha256
import logging

import pandas as pd
from PIL import Image
import streamlit as st
import torch

from src.kidney_ct.inference import (Prediction, UploadError, UploadLimits, decode_upload,
                                     load_classifier, load_segmenter, mask_views, predict)
from src.kidney_ct.input_validation import REJECTION_MESSAGE, load_input_validator, validate_input
from src.kidney_ct.annotation_data import AI_MASK_BANNER
from .components import DISCLAIMER, heading, legend, png, stats
from .context import Context

LOG = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def models(classifier_sha: str, segmenter_sha: str | None, ctx: Context):
    """Keep one verified model instance for each pair of checkpoint digests."""
    torch.set_num_threads(ctx.settings["torch_threads"])
    return (load_classifier(ctx.workspace, ctx.settings),
            load_segmenter(ctx.workspace, ctx.segmentation, classifier_sha256=classifier_sha))


@st.cache_resource(show_spinner=False)
def input_validator(classifier_sha: str, bank_sha: str, ctx: Context):
    return load_input_validator(ctx.workspace, ctx.settings)


def infer_upload(ctx: Context, filename: str, content: bytes) -> tuple[Image.Image, Prediction, str, str | None]:
    """Use the same upload validation for both uploaded and local sample bytes."""
    image = decode_upload(filename, content, UploadLimits(**ctx.settings["upload"]))
    classifier, segmenter = models(ctx.settings["checkpoint_sha256"], ctx.segmentation["checkpoint_sha256"], ctx)
    gate = input_validator(ctx.settings["checkpoint_sha256"], ctx.settings["input_validation"]["bank_sha256"], ctx)
    validate_input(image, classifier, gate)
    return image, predict(image, classifier, segmenter), classifier.name, segmenter.name if segmenter else None


def show_result(ctx: Context, image: Image.Image, result: Prediction,
                classifier_name: str, segmenter_name: str | None) -> None:
    score = result.scores[result.category]
    if result.category == "Normal":
        with st.container(border=True, key="card_normal"):
            st.subheader("Normal")
            st.write(f"Model score (softmax) · {score:.1%}")
            st.caption(f"Inference time · {result.elapsed_seconds:.2f} s")
            st.image(image, caption="Original", width="stretch")
        if score < ctx.settings["low_score_threshold"]:
            st.warning("Low model score. Treat this prediction with caution.")
        return

    stats([
        ("◎", "Predicted class", result.category, "Classifier output"),
        ("≋", "Model score (softmax)", f"{score:.1%}", "Score for predicted class"),
        ("▧", "Mask area", "–" if result.mask_area is None else f"{result.mask_area:.2%}", "Share of the image"),
        ("◷", "Inference time", f"{result.elapsed_seconds:.2f} s", "Model processing"),
    ])
    if score < ctx.settings["low_score_threshold"]:
        st.warning("Low model score. Treat this prediction with caution.")
    images = [("Original", image)]
    if result.mask is None:
        st.info("Segmentation model not trained yet. Classification-only mode.")
    else:
        colored, highlighted = mask_views(image, result.mask, ctx.settings["colors"])
        images.extend([("Generated mask", colored), ("Highlighted image", highlighted)])
    for index, (column, (label, rendered)) in enumerate(zip(st.columns(len(images), gap="medium"), images)):
        with column, st.container(border=True, key=f"card_image_{index}"):
            st.subheader(label)
            st.image(rendered, width="stretch")

    score_data = pd.DataFrame({"Class": list(result.scores), "Model score (softmax)": list(result.scores.values())})
    with st.container(border=True, key="card_scores"):
        st.subheader("Class scores")
        st.caption("Softmax scores for the four classifier outputs")
        st.bar_chart(score_data, x="Class", y="Model score (softmax)", horizontal=True, color="#1B4D3A")
    with st.container(border=True, key="card_explanation"):
        st.subheader("Explain this result")
        st.markdown(f"**Where** · {result.category}" + (f" · mask centroid in the {result.region}." if result.region else "."))
        if result.mask is not None:
            st.caption("Each color denotes the predicted class of those mask pixels.")
            legend(ctx.settings["colors"])
        how = f"{classifier_name} assigns scores to the CT slice."
        if segmenter_name:
            how += f" {segmenter_name} assigns a label to each pixel."
        st.write(f"**How** · {how}")
        st.write("**Why** · Compare the highlighted area with the original image.")
        st.write("**Check** · Mask area unavailable." if result.mask_area is None else f"**Check** · Mask area {result.mask_area:.2%}.")
        if result.empty_mask:
            st.warning("The segmenter returned an empty mask for an abnormal classification.")
        elif result.disagreement:
            st.warning(f"The classifier predicted {result.category}, while most marked pixels were {result.dominant_class}.")
    if result.mask is not None:
        st.download_button("Download highlighted image", png(highlighted), "highlighted.png",
                           "image/png", icon=":material/download:", on_click="ignore")
        st.download_button("Download mask PNG", png(result.mask), "mask.png",
                           "image/png", icon=":material/download:", on_click="ignore")


def handle_input(ctx: Context, filename: str, content: bytes) -> None:
    """Report typed input failures through the same path as the upload widget."""
    identity = (filename, sha256(content).hexdigest(), ctx.settings["checkpoint_sha256"],
                ctx.segmentation["checkpoint_sha256"], ctx.segmentation.get("deployment_sha256"),
                ctx.settings["input_validation"]["bank_sha256"])
    try:
        if st.session_state.get("ct_input_id") != identity:
            with st.spinner("Analyzing the CT slice…", show_time=True):
                result = infer_upload(ctx, filename, content)
            st.session_state["ct_result"] = result
            st.session_state["ct_input_id"] = identity
        show_result(ctx, *st.session_state["ct_result"])
    except UploadError as exc:
        st.session_state.pop("ct_result", None)
        st.session_state.pop("ct_input_id", None)
        LOG.info("Image rejected: %s", exc.problem.name)
        st.error(REJECTION_MESSAGE)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        LOG.error("Inference failed: %s", type(exc).__name__)
        st.error("The model could not analyze this image. Check the model files and configuration.")


def render(ctx: Context) -> None:
    with st.container(border=True, key="card_hero"):
        heading("CT image analysis", "Analyze a kidney CT slice",
                "Upload a slice or choose a test sample to see the model’s prediction.")
        st.caption("The upload check measures similarity to the training data. A non-kidney CT may still pass.")
        st.html('<a class="ct-action" href="#ct-image-input">Choose a CT image</a>')
        source = st.pills("Image source", ["Upload image", "Load a sample from the test split"],
                          default="Upload image", key="ct_source")
    st.caption(DISCLAIMER)
    if ctx.segmentation.get("use_ai_masks_without_review"):
        st.caption(AI_MASK_BANNER)
    chosen = None
    st.html('<div id="ct-image-input" style="scroll-margin-top:75px"></div>')
    if source == "Upload image":
        limits = ctx.settings["upload"]
        size = limits["max_bytes"] / (1024 ** 2)
        st.caption(f"JPG, JPEG or PNG · application limit {size:g} MiB · minimum "
                   f"{limits['min_width']} × {limits['min_height']} pixels")
        uploaded = st.file_uploader("Upload a CT slice", type=["jpg", "jpeg", "png"], key="ct_upload")
        if uploaded is not None:
            chosen = uploaded.name, uploaded.getvalue()
    elif source:
        samples = {r["relative_path"]: r["class"] for r in ctx.retained_test()}
        sample = st.selectbox("Test sample", list(samples), index=None,
                              format_func=lambda p: f"{p.rsplit('/', 1)[-1]} · {samples[p]}")
        if sample:
            try:
                path = ctx.data / sample
                chosen = path.name, path.read_bytes()
            except OSError:
                st.error("The selected test image is unavailable.")
    if chosen:
        handle_input(ctx, *chosen)
    else:
        st.session_state.pop("ct_result", None)
        st.session_state.pop("ct_input_id", None)
