"""Render automatic inference and its factual explanation."""

from functools import partial
from hashlib import sha256
from html import escape
import logging
import json
import os
from urllib.request import urlopen
from pathlib import Path

import numpy as np
from PIL import Image
import streamlit as st
import torch

from src.kidney_ct.app_localization import load_policy, localize_for_display, lesion_evidence
from src.kidney_ct.config import CLASSES
from src.kidney_ct.preprocessing import Letterbox
from src.kidney_ct.inference import (UPLOAD_EXTENSIONS, Prediction, UploadError, UploadLimits, UploadProblem,
                                     decode_upload, load_classifier, load_segmenter, mask_views, mask_logits, predict)
from src.kidney_ct.input_validation import (WARNING_MESSAGE, GateReading, GateRejection, InputValidator, UploadTier,
                                            load_input_validator, validate_input, validate_appearance)
from .approximate_overlay import mark_approximate, visibility_mask
from .components import heading, legend, png, stats
from .context import Context

LOG = logging.getLogger(__name__)


def candidate_mask(image: Image.Image, evidence: np.ndarray, category: str) -> Image.Image | None:
    """Encode the connected relative peak for display as an exploratory candidate."""
    from scipy import ndimage

    values = np.asarray(evidence, dtype=np.float32)
    if values.shape != (image.height, image.width) or not np.isfinite(values).all():
        raise ValueError("Invalid evidence map")
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-6:
        return None
    label = CLASSES.index(category)
    if label == 0:
        return None
    labels, _ = ndimage.label(values >= low + 0.9 * (high - low), structure=np.ones((3, 3)))
    peak = np.unravel_index(int(values.argmax()), values.shape)
    region = labels == labels[peak]
    return Image.fromarray(region.astype(np.uint8) * label)


class DisplayPrediction:
    """Attach display-only evidence to predictions from any loaded model version."""

    def __init__(self, prediction, evidence):
        self.prediction = prediction
        self.evidence = evidence

    def __getattr__(self, name):
        return getattr(self.prediction, name)


def exploratory_evidence(image, segmenter, category):
    """Return display-only class evidence for an empty segmentation."""
    label = CLASSES.index(category)
    if label == 0 or not segmenter.class_conditioned:
        return None
    params = segmenter.preprocessing
    box = Letterbox(params["image_size"], params["padding_value"])
    logits = mask_logits(image, segmenter)
    evidence = lesion_evidence(logits, segmenter.offsets, label, box, image.size, "class_probability")
    return evidence if np.isfinite(evidence).all() else None


@st.cache_resource(show_spinner=False)
def models(classifier_sha: str, segmenter_sha: str | None, ctx: Context):
    """Keep one verified model instance for each pair of checkpoint digests."""
    torch.set_num_threads(ctx.settings["torch_threads"])
    return (load_classifier(ctx.workspace, ctx.settings),
            load_segmenter(ctx.workspace, ctx.segmentation, classifier_sha256=classifier_sha))


@st.cache_resource(show_spinner=False)
def input_validator(classifier_sha: str, bank_sha: str, ctx: Context):
    bank = ctx.workspace / ctx.settings["input_validation"]["bank"]
    if bank.is_file():
        return load_input_validator(ctx.workspace, ctx.settings)
    url = os.environ.get("INPUT_VALIDATION_BANK_URL")
    if not url:
        try:
            url = st.secrets.get("INPUT_VALIDATION_BANK_URL")
        except FileNotFoundError:
            url = None
    if not url:
        return None
    if not url.startswith("https://"):
        raise ValueError("The private input validation bank URL must use HTTPS.")
    try:
        with urlopen(url, timeout=30) as response:
            data = response.read(32 * 1024 * 1024 + 1)
    except OSError as exc:
        raise ValueError("Could not retrieve the private input validation bank.") from None
    if len(data) > 32 * 1024 * 1024:
        raise ValueError("Input validation bank exceeds the expected size.")
    return load_input_validator(ctx.workspace, ctx.settings, data)


def _gate(ctx: Context) -> InputValidator | None:
    return input_validator(ctx.settings["checkpoint_sha256"], ctx.settings["input_validation"]["bank_sha256"], ctx)


def infer_upload(ctx: Context, filename: str, content: bytes) -> tuple[Image.Image, Prediction, str, str | None, GateReading]:
    """Use the same upload validation for both uploaded and local sample bytes."""
    image = decode_upload(filename, content, UploadLimits(**ctx.settings["upload"]))
    classifier, segmenter = models(ctx.settings["checkpoint_sha256"], ctx.segmentation["checkpoint_sha256"], ctx)
    gate = _gate(ctx)
    reading = validate_input(image, classifier, gate) if gate else validate_appearance(image, ctx.settings["input_validation"])
    localize = None
    policy_path = ctx.settings.get("localization_policy")
    if segmenter is not None and segmenter.class_conditioned and policy_path:
        policy = load_policy(ctx.workspace / policy_path, ctx.segmentation["checkpoint_sha256"],
                             ctx.segmentation["deployment_sha256"])
        localize = partial(localize_for_display, policy=policy)
    result = predict(image, classifier, segmenter, localize=localize)
    if result.category != "Normal" and not result.approximate and (
        result.mask is None or result.empty_mask
    ) and segmenter is not None:
        result = DisplayPrediction(result, exploratory_evidence(image, segmenter, result.category))
    return image, result, classifier.name, segmenter.name if segmenter else None, reading


def _show_gate(reading: GateReading) -> None:
    if reading.metric == "appearance only":
        st.caption("Tier 2 · Appearance checks passed. Training-data similarity could not be checked.")
        return
    score = "unavailable" if reading.score is None else f"{reading.score:.5f}"
    limits = (f"warning threshold {reading.threshold:.5f} · hard cutoff {reading.hard_threshold:.5f}"
              if reading.hard_threshold is not None else f"threshold {reading.threshold:.5f}")
    st.caption(f"Tier {reading.tier.value} · Gate score ({reading.metric}) {score} · {limits}")
    if reading.tier is UploadTier.WARN:
        st.warning(WARNING_MESSAGE)


def show_result(ctx: Context, image: Image.Image, result: Prediction,
                classifier_name: str, segmenter_name: str | None, reading: GateReading) -> None:
    _show_gate(reading)
    report = {"prediction": result.category, "softmax": result.scores,
              "image_size": image.size, "approximate": result.approximate,
              "localization_available": result.mask is not None and not result.empty_mask,
              "exploratory_heatmap_available": getattr(result, "evidence", None) is not None,
              "classifier": classifier_name, "segmenter": segmenter_name,
              "disclosure": "Research output. Model scores are uncalibrated. Regions are unverified."}
    st.download_button("Download analysis JSON", json.dumps(report, indent=2),
                       "analysis.json", "application/json", on_click="ignore")
    score = result.scores[result.category]
    if result.category == "Normal":
        with st.container(border=True, key="card_normal"):
            st.subheader("Normal")
            st.write(f"Model score (softmax) · {score:.1%}")
            st.write("No lesion detected")
            st.caption("Normal is the classifier prediction. Segmentation is skipped for this class.")
            st.dataframe([{"Class": k, "Model score": f"{v:.2%}"} for k,v in result.scores.items()],
                         hide_index=True, width="stretch")
            st.caption(f"Inference time · {result.elapsed_seconds:.2f} s")
            st.image(image, caption="Original", width="stretch")
        if score < ctx.settings["low_score_threshold"]:
            st.warning("Low model score. Treat this prediction with caution.")
        return

    has_region = result.mask is not None and not result.empty_mask
    status = ("approximate (low confidence)" if result.approximate else "model mask" if has_region
              else "exploratory candidate" if getattr(result, "evidence", None) is not None else "no region found")
    stats([
        ("target", "Predicted class", result.category, "Classifier output"),
        ("activity", "Model score (softmax)", f"{score:.1%}", "Score for predicted class"),
        ("scan-search", "Localization", "Approximate" if result.approximate else "Model mask" if has_region else "Candidate" if getattr(result, "evidence", None) is not None else "Unavailable",
         "Segmentation output"),
        ("clock", "Inference time", f"{result.elapsed_seconds:.2f} s", "Model processing"),
    ])
    if score < ctx.settings["low_score_threshold"]:
        st.warning("Low model score. Treat this prediction with caution.")
    images = [("Original", image)]
    enlarged_for_display = False
    if has_region:
        opacity = st.slider("Segmentation overlay opacity", 0.1, 0.9, 0.48, 0.04, key="ct_overlay_opacity")
        magnification = st.slider("Lesion-region magnification", 1.0, 4.0, 2.0, 0.25, key="ct_region_magnification")
        colored, highlighted = mask_views(image, result.mask, ctx.settings["colors"], opacity=opacity)
        if result.approximate:
            mark_approximate(highlighted, result.mask, ctx.settings["colors"][result.category])
        display_mask, enlarged_for_display = visibility_mask(result.mask)
        if enlarged_for_display:
            display_colored, display_highlighted = mask_views(image, display_mask, ctx.settings["colors"], opacity=opacity)
            if result.approximate:
                mark_approximate(display_highlighted, display_mask, ctx.settings["colors"][result.category])
        else:
            display_colored, display_highlighted = colored, highlighted
        labels = np.asarray(display_mask)
        ys, xs = np.nonzero(labels)
        zoom = None
        if len(xs):
            half_width = max(16, int((xs.max()-xs.min()+1) * 1.2 / magnification))
            half_height = max(16, int((ys.max()-ys.min()+1) * 1.2 / magnification))
            center_x, center_y = (int(xs.min()+xs.max())//2, int(ys.min()+ys.max())//2)
            x0, x1 = max(0,center_x-half_width), min(image.width,center_x+half_width+1)
            y0, y1 = max(0,center_y-half_height), min(image.height,center_y+half_height+1)
            zoom = display_highlighted.crop((x0,y0,x1,y1))
        images.extend([("Generated mask", display_colored), ("Highlighted image", display_highlighted)])
        if zoom is not None: images.append(("Lesion region · display zoom",zoom))
    elif getattr(result, "evidence", None) is not None:
        evidence = getattr(result, "evidence", None)
        candidate = candidate_mask(image, evidence, result.category)
        if candidate is not None:
            display_candidate, enlarged_for_display = visibility_mask(candidate)
            candidate_colored, candidate_overlay = mask_views(image, display_candidate, ctx.settings["colors"])
            images.extend([("Candidate mask · exploratory", candidate_colored),
                           ("Candidate overlay · exploratory", candidate_overlay)])
            st.caption(f"The candidate shows the strongest connected relative evidence region. "
                       f"Peak pixel score: {float(np.max(evidence)):.3f}.")
        else:
            st.info("The evidence map is uniform. No candidate region is available.")
    elif result.empty_mask:
        images.extend([("Generated mask", None), ("Highlighted image", None)])
    else:
        st.info("Segmentation is unavailable for this image.")
    for index, (column, (label, rendered)) in enumerate(zip(st.columns(len(images), gap="medium"), images)):
        with column, st.container(border=True, key=f"card_image_{index}"):
            st.subheader(label)
            if rendered is None:
                st.info("No region could be localized.")
            else:
                st.image(rendered, width="stretch")
    if enlarged_for_display:
        st.caption("Small regions are enlarged for visibility in this view. Downloaded masks retain their original pixels.")

    with st.container(border=True, key="card_scores"):
        st.subheader("Class scores")
        st.caption("Softmax scores for the four classifier outputs")
        bars = []
        for label, probability in result.scores.items():
            color = ctx.settings["colors"].get(label, [27, 77, 58])
            rgb = ",".join(str(int(channel)) for channel in color)
            width = max(0.0, min(100.0, float(probability) * 100))
            bars.append(
                f'<div class="ct-prob-row"><div class="ct-prob-label"><span>{escape(label)}</span>'
                f'<strong>{width:.1f}%</strong></div><div class="ct-prob-track">'
                f'<div class="ct-prob-fill" role="progressbar" aria-label="{escape(label)} model score" '
                f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{width:.1f}" '
                f'style="--ct-prob-width:{width:.2f}%;--ct-prob-color:rgb({rgb})"></div></div></div>'
            )
        st.markdown(
            '<style>@keyframes ct-prob-fill{from{width:0}to{width:var(--ct-prob-width)}}'
            '.ct-prob-row{margin:12px 0}.ct-prob-label{display:flex;justify-content:space-between;'
            'margin-bottom:5px;font-size:.9rem}.ct-prob-track{height:10px;background:#e8eee9;'
            'border-radius:99px;overflow:hidden}.ct-prob-fill{height:100%;width:var(--ct-prob-width);'
            'background:var(--ct-prob-color);border-radius:inherit;animation:ct-prob-fill 750ms '
            'cubic-bezier(.2,.75,.25,1) both}@media(prefers-reduced-motion:reduce){.ct-prob-fill{animation:none}}'
            '</style><div class="ct-probabilities">' + "".join(bars) + "</div>",
            unsafe_allow_html=True,
        )
    with st.container(border=True, key="card_explanation"):
        st.subheader("Explain this result")
        st.markdown(f"**Where** · {result.category}" + (f" · mask centroid in the {result.region}." if result.region else "."))
        if has_region:
            st.caption("Each color denotes the predicted class of those mask pixels.")
            legend(ctx.settings["colors"])
        how = f"{classifier_name} assigns scores to the CT slice."
        if segmenter_name:
            how += f" {segmenter_name} assigns a label to each pixel."
        st.write(f"**How** · {how}")
        st.write("Segmentation and classification are separate models; the classifier can detect a lesion class that the segmenter cannot localize.")
        if has_region:
            st.write("**Why** · Compare the highlighted area with the original image.")
        st.write(f"Localization: {status}")
        if result.approximate:
            st.warning("Approximate region. This fallback rarely overlapped the validation reference masks.")
        if getattr(result, "evidence", None) is not None:
            st.info("No segmentation boundary was found. The candidate is exploratory.")
        elif result.empty_mask:
            st.warning("The classifier predicted an abnormal class, and no region could be localized.")
        elif result.disagreement:
            st.warning(f"The classifier predicted {result.category}, while most marked pixels were {result.dominant_class}.")
    if has_region:
        st.download_button("Download highlighted image", png(highlighted), "highlighted.png",
                           "image/png", icon=":material/download:", on_click="ignore")
        mask_name = "approximate_region.png" if result.approximate else "mask.png"
        st.download_button("Download approximate region PNG" if result.approximate else "Download mask PNG",
                           png(result.mask), mask_name,
                           "image/png", icon=":material/download:", on_click="ignore")
    elif getattr(result, "evidence", None) is not None:
        candidate = candidate_mask(image, getattr(result, "evidence", None), result.category)
        if candidate is not None:
            _, overlay = mask_views(image, candidate, ctx.settings["colors"])
            st.download_button("Download candidate mask", png(candidate),
                               "candidate_mask.png", "image/png", on_click="ignore")
            st.download_button("Download candidate overlay", png(overlay),
                               "candidate_overlay.png", "image/png", on_click="ignore")


def handle_input(ctx: Context, filename: str, content: bytes) -> None:
    """Report typed input failures through the same path as the upload widget."""
    gate_config = ctx.settings["input_validation"]
    identity = ("display-evidence-v2", filename, sha256(content).hexdigest(), ctx.settings["checkpoint_sha256"],
                ctx.segmentation["checkpoint_sha256"], ctx.segmentation.get("deployment_sha256"),
                gate_config["bank_sha256"], gate_config.get("calibrated_hard_distance_threshold"),
                gate_config.get("minimum_dark_border_fraction"), ctx.settings.get("localization_policy"))
    try:
        if st.session_state.get("ct_input_id") != identity:
            preview = st.empty()
            preview.html('<div class="ct-skeleton" aria-hidden="true"></div>')
            try:
                with st.spinner("Analyzing the CT slice…", show_time=True):
                    result = infer_upload(ctx, filename, content)
            finally:
                preview.empty()
            st.session_state["ct_result"] = result
            st.session_state["ct_input_id"] = identity
        show_result(ctx, *st.session_state["ct_result"])
    except UploadError as exc:
        st.session_state.pop("ct_result", None)
        st.session_state.pop("ct_input_id", None)
        LOG.info("Image rejected: %s", exc.problem.name)
        if isinstance(exc, GateRejection):
            st.error(exc.reason)
            _show_gate(exc.reading)
        else:
            upload = ctx.settings["upload"]
            reason = exc.problem.value
            if exc.problem is UploadProblem.TOO_SMALL:
                reason = f"Image resolution below {upload['min_width']}×{upload['min_height']}."
            st.error(reason)
            try:
                gate = _gate(ctx)
            except (OSError, ValueError, KeyError):
                st.caption("Tier 1 · Gate score unavailable · threshold unavailable.")
            else:
                _show_gate(GateReading(UploadTier.REJECT, "embedding distance", None,
                                       gate.distance_threshold, gate.hard_cutoff))
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        LOG.error("Inference failed: %s", type(exc).__name__)
        st.error("The model could not analyze this image. Check the model files and configuration.")


def render(ctx: Context) -> None:
    from .sample_picker import picker
    chosen = picker(ctx, UPLOAD_EXTENSIONS)
    with st.expander("Input verification tiers", expanded=True):
        st.markdown("**Tier 1 · Rejected** — Stops prediction when image format, appearance or similarity checks fail.")
        st.markdown("**Tier 2 · Caution** — Runs prediction when the image is within the warning range. Results may be less reliable.")
        st.markdown("**Tier 3 · Accepted** — Runs prediction when appearance and training-data similarity checks pass. This check does not establish medical accuracy.")
    if chosen:
        handle_input(ctx, *chosen)
    else:
        st.session_state.pop("ct_result", None)
        st.session_state.pop("ct_input_id", None)
