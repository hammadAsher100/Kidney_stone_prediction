"""Render automatic inference and its factual explanation."""

from hashlib import sha256
from html import escape
from inspect import signature
import logging
import json
import os
from types import SimpleNamespace
from urllib.request import urlopen
from pathlib import Path

import numpy as np
from PIL import Image
import streamlit as st
import torch
import torch.nn.functional as F

from src.kidney_ct.config import CLASSES
from src.kidney_ct.explainability import classifier_gradcam, concise_llm_explanation, openrouter_api_key
from src.kidney_ct.inference import (UPLOAD_EXTENSIONS, Prediction, UploadError, UploadLimits, UploadProblem,
                                     decode_upload, load_classifier, load_segmenter, mask_views, predict)
from src.kidney_ct.input_validation import (WARNING_MESSAGE, GateReading, GateRejection, InputValidator, UploadTier,
                                            load_input_validator, validate_input, validate_appearance)
from src.kidney_ct.preprocessing import app_tensor
from .mask_display import visibility_mask
from .components import heading, legend, stats
from .context import Context

LOG = logging.getLogger(__name__)
MASK_CLASS_IDS = {"Cyst": 1, "Tumor": 2, "Stone": 3}


def _activation_candidate(image: Image.Image, classifier, category: str) -> Image.Image | None:
    """Build a class-activation candidate locally for Tier 2 compatibility.

    This duplicates the small Grad-CAM path intentionally: Streamlit Cloud can
    briefly load a new UI module beside an older cached inference module.
    """
    if category not in MASK_CLASS_IDS:
        return None
    activations: list[torch.Tensor] = []
    model = classifier.model
    handle = model.layer4.register_forward_hook(lambda _module, _inputs, output: activations.append(output))
    try:
        with torch.inference_mode(False), torch.enable_grad():
            inputs = app_tensor(image, classifier.preprocessing).unsqueeze(0).requires_grad_(True)
            logits = model(inputs)
            if not activations or logits.shape != (1, len(CLASSES)):
                return None
            feature = activations[-1]
            feature_gradient, input_gradient = torch.autograd.grad(
                logits[0, CLASSES.index(category)], (feature, inputs), retain_graph=False, create_graph=False,
            )
            weights = feature_gradient.mean(dim=(2, 3), keepdim=True)
            raw = (weights * feature).sum(dim=1, keepdim=True)
            cam = torch.relu(raw)
            if not torch.isfinite(cam).all() or float(cam.detach().max().item()) <= 1e-8:
                cam = raw.abs()
            if not torch.isfinite(cam).all() or float(cam.detach().max().item()) <= 1e-8:
                cam = input_gradient.abs().mean(dim=1, keepdim=True)
            cam = F.interpolate(cam, size=(image.height, image.width), mode="bilinear", align_corners=False)[0, 0]
            if not torch.isfinite(cam).all() or float(cam.detach().max().item()) <= 1e-8:
                return None
            flat = cam.flatten()
            count = max(1, round(flat.numel() * 0.05))
            cutoff = torch.topk(flat, count, sorted=False).values.min()
            selected = (cam >= cutoff).detach().cpu().numpy()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
    labels = np.zeros((image.height, image.width), dtype=np.uint8)
    labels[selected] = MASK_CLASS_IDS[category]
    return Image.fromarray(labels, mode="L") if selected.any() else None


def _display_prediction(prediction, *, mask: Image.Image | None = None, exploratory: bool = False):
    """Normalize old and current Prediction objects to the fields used by UI."""
    if mask is None:
        mask = getattr(prediction, "mask", None)
    labels = np.asarray(mask) if mask is not None else None
    ys, xs = np.nonzero(labels) if labels is not None else (np.array([], dtype=int), np.array([], dtype=int))
    dominant = getattr(prediction, "dominant_class", None)
    if len(xs):
        dominant = next((name for name, value in MASK_CLASS_IDS.items()
                         if value == int(np.bincount(labels[ys, xs].astype(int), minlength=4).argmax())), None)
    region = getattr(prediction, "region", None)
    if len(xs):
        vertical = "upper" if ys.mean() < labels.shape[0] / 2 else "lower"
        horizontal = "left" if xs.mean() < labels.shape[1] / 2 else "right"
        region = f"{vertical} {horizontal} of the image"
    area = (len(xs) / labels.size) if labels is not None else getattr(prediction, "mask_area", None)
    return SimpleNamespace(
        category=prediction.category, scores=prediction.scores,
        elapsed_seconds=prediction.elapsed_seconds, mask=mask, mask_area=area, region=region,
        dominant_class=dominant, exploratory_candidate=bool(exploratory),
        empty_mask=labels is not None and not bool(labels.any()),
        disagreement=dominant is not None and dominant != prediction.category,
    )


@st.cache_resource(show_spinner=False)
def models(classifier_sha: str, specialist_manifest_sha: str, ctx: Context):
    """Keep one verified model instance for each pair of checkpoint digests."""
    torch.set_num_threads(ctx.settings["torch_threads"])
    return (load_classifier(ctx.workspace, ctx.settings),
            load_segmenter(ctx.workspace, ctx.segmentation, classifier_sha256=classifier_sha))


@st.cache_resource(show_spinner=False)
def input_validator(classifier_sha: str, bank_sha: str, ctx: Context):
    bank_name = ctx.settings["input_validation"].get("bank")
    bank = ctx.workspace / bank_name if bank_name else None
    if bank is not None and bank.is_file():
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
    return input_validator(ctx.settings["checkpoint_sha256"],
                           ctx.settings["input_validation"].get("bank_sha256") or "appearance-only", ctx)


def infer_upload(ctx: Context, filename: str, content: bytes) -> tuple[Image.Image, Prediction, str, str | None, GateReading]:
    """Use the same upload validation for both uploaded and local sample bytes."""
    image = decode_upload(filename, content, UploadLimits(**ctx.settings["upload"]))
    classifier, segmenter = models(ctx.settings["checkpoint_sha256"], ctx.segmentation["manifest_sha256"], ctx)
    gate = _gate(ctx)
    reading = validate_input(image, classifier, gate) if gate else validate_appearance(image, ctx.settings["input_validation"])
    caution = reading.tier is UploadTier.WARN
    # Streamlit Cloud can keep an older inference module in memory during a
    # deployment restart. Avoid crashing on its pre-Tier-2 `predict` signature;
    # normal classifier/segmenter prediction still works until the app reloads.
    supports_caution = "tier2_caution" in signature(predict).parameters
    if caution and not supports_caution:
        LOG.warning("Loaded inference module predates Tier 2 candidate support; restart app to refresh it.")
    result = (predict(image, classifier, segmenter, tier2_caution=True)
              if caution and supports_caution else predict(image, classifier, segmenter))
    existing_mask = getattr(result, "mask", None)
    existing_candidate = bool(getattr(result, "exploratory_candidate", False))
    if caution and result.category != "Normal" and (existing_mask is None or not np.asarray(existing_mask).any()):
        candidate = _activation_candidate(image, classifier, result.category)
        if candidate is not None and np.asarray(candidate).any():
            result = _display_prediction(result, mask=candidate, exploratory=True)
        else:
            result = _display_prediction(result, exploratory=existing_candidate)
    else:
        result = _display_prediction(result, exploratory=existing_candidate)
    return image, result, classifier.name, segmenter.name if segmenter else None, reading


def _show_gate(reading: GateReading) -> None:
    if reading.metric == "appearance only":
        st.caption("Accepted · Appearance checks passed. Training-data similarity could not be checked.")
        return
    score = "unavailable" if reading.score is None else f"{reading.score:.5f}"
    limits = (f"warning threshold {reading.threshold:.5f} · hard cutoff {reading.hard_threshold:.5f}"
              if reading.hard_threshold is not None else f"threshold {reading.threshold:.5f}")
    similarity = "Similarity caution" if reading.tier is UploadTier.WARN else "Similarity passed"
    st.caption(f"Accepted · {similarity} · Gate score ({reading.metric}) {score} · {limits}")
    if reading.tier is UploadTier.WARN:
        st.warning(WARNING_MESSAGE)


def _explanation_facts(image: Image.Image, result: Prediction,
                       classifier_name: str, segmenter_name: str | None) -> dict:
    """Build compact evidence for explanation without including image bytes."""
    ordered = sorted(result.scores.items(), key=lambda item: item[1], reverse=True)
    mask = getattr(result, "mask", None)
    ys = xs = np.array([], dtype=int)
    if mask is not None:
        labels = np.asarray(mask)
        if labels.ndim == 2:
            ys, xs = np.nonzero(labels)
    mask_geometry = None
    if len(xs):
        mask_geometry = {
            "area_percent": round(100.0 * len(xs) / (image.width * image.height), 3),
            "bbox_percent_xyxy": [
                round(100.0 * float(xs.min()) / image.width, 1),
                round(100.0 * float(ys.min()) / image.height, 1),
                round(100.0 * float(xs.max() + 1) / image.width, 1),
                round(100.0 * float(ys.max() + 1) / image.height, 1),
            ],
            "center_percent_xy": [
                round(100.0 * float(xs.mean()) / image.width, 1),
                round(100.0 * float(ys.mean()) / image.height, 1),
            ],
        }
    top_margin = float(ordered[0][1] - ordered[1][1]) if len(ordered) > 1 else None
    return {
        "predicted_class": result.category,
        "classifier_scores": {name: round(float(value), 5) for name, value in ordered},
        "top_two_score_gap": round(top_margin, 5) if top_margin is not None else None,
        "score_note": "Softmax scores are not calibrated probabilities.",
        "mask_geometry": mask_geometry,
        "mask_type": ("classifier-activation exploratory candidate" if getattr(result, "exploratory_candidate", False)
                      else ("specialist model mask" if mask_geometry else "none")),
        "classifier_model": classifier_name,
        "segmentation_model": segmenter_name if result.category != "Normal" else None,
        "image_size": [image.width, image.height],
        "mask_reference_note": "Model-generated output; not independently medically verified.",
    }


def _render_explanation(ctx: Context, image: Image.Image, result: Prediction,
                        classifier, classifier_name: str, segmenter_name: str | None) -> None:
    """Show local model evidence and an optional short text-only LLM summary."""
    facts = _explanation_facts(image, result, classifier_name, segmenter_name)
    ordered = sorted(result.scores.items(), key=lambda item: item[1], reverse=True)
    gap = float(ordered[0][1] - ordered[1][1]) if len(ordered) > 1 else 0.0
    mask_geometry = facts["mask_geometry"]
    with st.container(border=True, key="card_explanation"):
        st.subheader("Explain this result")
        st.write(f"**Why** · {result.category} received the highest classifier score ({ordered[0][1]:.1%}); "
                 f"the gap to the next class is {gap:.1%}. This describes the model decision, not a medical reason.")
        if mask_geometry:
            x0, y0, x1, y1 = mask_geometry["bbox_percent_xyxy"]
            st.write(f"**Where** · The {facts['mask_type']} covers {mask_geometry['area_percent']:.2f}% of the image; "
                     f"its bounding box spans x {x0:.1f}–{x1:.1f}% and y {y0:.1f}–{y1:.1f}%.")
        elif result.category == "Normal":
            st.write("**Where** · No lesion mask is generated for a Normal classifier prediction.")
        else:
            st.write("**Where** · The specialist did not localize a mask region.")
        route = ("Normal predictions skip segmentation." if result.category == "Normal" else
                 f"The classifier routes this image to the {segmenter_name or 'class-specific'} segmentation model.")
        st.write(f"**How** · {classifier_name} classifies the slice. {route}")
        st.caption("The displayed mask is a model output. The score is not calibrated, and the mask is not medical verification.")
        if "ct_gradcam" not in st.session_state and "ct_gradcam_error" not in st.session_state:
            try:
                st.session_state["ct_gradcam"] = classifier_gradcam(image, classifier, result.category)
                st.session_state["ct_gradcam_error"] = None
            except (RuntimeError, ValueError):
                st.session_state["ct_gradcam"] = None
                st.session_state["ct_gradcam_error"] = "unavailable"
        cam = st.session_state.get("ct_gradcam")
        if cam is not None:
            cam_column, _middle, _right = st.columns(3, gap="medium")
            with cam_column:
                st.image(cam, caption="Grad-CAM influence map; not a lesion mask.", width="stretch")
        elif st.session_state.get("ct_gradcam_error"):
            st.caption("Grad-CAM could not be generated for this prediction.")

        if "ct_llm_explanation" not in st.session_state and "ct_llm_error" not in st.session_state:
            api_key = openrouter_api_key(ctx.workspace)
            if not api_key:
                st.session_state["ct_llm_explanation"] = None
                st.session_state["ct_llm_error"] = "OpenRouter key is not configured."
            else:
                try:
                    with st.spinner("Summarizing model evidence…"):
                        st.session_state["ct_llm_explanation"] = concise_llm_explanation(facts, api_key)
                    st.session_state["ct_llm_error"] = None
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    LOG.warning("OpenRouter explanation failed: %s", type(exc).__name__)
                    st.session_state["ct_llm_explanation"] = None
                    st.session_state["ct_llm_error"] = "The optional AI summary is unavailable; local evidence above is still valid."
        explanation = st.session_state.get("ct_llm_explanation")
        if explanation:
            st.markdown("**AI explanation · Nemotron**")
            st.text(explanation)
            st.caption("Only structured prediction scores and mask geometry were sent; the image was not uploaded to OpenRouter.")
        elif st.session_state.get("ct_llm_error"):
            st.caption(st.session_state["ct_llm_error"])


def show_result(ctx: Context, image: Image.Image, result: Prediction,
                classifier_name: str, segmenter_name: str | None, reading: GateReading) -> None:
    _show_gate(reading)
    classifier, _segmenter = models(ctx.settings["checkpoint_sha256"], ctx.segmentation["manifest_sha256"], ctx)
    report = {"prediction": result.category, "softmax": result.scores,
              "image_size": image.size,
              "localization_available": result.mask is not None and not result.empty_mask,
              "mask_kind": ("exploratory_classifier_activation" if result.exploratory_candidate else
                            ("specialist_segmentation" if result.mask is not None else "none")),
              "tier2_fallback_used": result.exploratory_candidate,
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
        _render_explanation(ctx, image, result, classifier, classifier_name, segmenter_name)
        return

    has_region = result.mask is not None and not result.empty_mask
    status = "exploratory candidate" if result.exploratory_candidate else ("model mask" if has_region else "no region localized")
    stats([
        ("target", "Predicted class", result.category, "Classifier output"),
        ("activity", "Model score (softmax)", f"{score:.1%}", "Score for predicted class"),
        ("scan-search", "Localization", "Exploratory candidate" if result.exploratory_candidate else ("Model mask" if has_region else "No region localized"),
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
        display_mask, enlarged_for_display = visibility_mask(result.mask)
        if enlarged_for_display:
            display_colored, display_highlighted = mask_views(image, display_mask, ctx.settings["colors"], opacity=opacity)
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
        mask_title = "Exploratory candidate mask" if result.exploratory_candidate else "Generated mask"
        overlay_title = "Highlighted image · exploratory" if result.exploratory_candidate else "Highlighted image"
        images.extend([(mask_title, display_colored), (overlay_title, display_highlighted)])
        if zoom is not None: images.append(("Lesion region · display zoom",zoom))
    else:
        images.extend([("Generated mask", None), ("Highlighted image", None)])
    for index, (column, (label, rendered)) in enumerate(zip(st.columns(len(images), gap="medium"), images)):
        with column, st.container(border=True, key=f"card_image_{index}"):
            st.subheader(label)
            if rendered is None:
                st.info("No region could be localized.")
            else:
                st.image(rendered, width="stretch")
    if enlarged_for_display:
        st.caption("Small regions are enlarged for visibility in this view. Downloaded masks retain their original pixels.")
    if result.exploratory_candidate:
        st.warning("Caution fallback: this region comes from classifier activation because the segmentation model returned an empty mask. It is an exploratory candidate, not a lesion boundary.")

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
    if has_region and result.disagreement:
        st.warning(f"The classifier predicted {result.category}, while most marked pixels were {result.dominant_class}.")
    _render_explanation(ctx, image, result, classifier, classifier_name, segmenter_name)
def handle_input(ctx: Context, filename: str, content: bytes) -> None:
    """Report typed input failures through the same path as the upload widget."""
    gate_config = ctx.settings["input_validation"]
    identity = ("decoded-mask-v3", filename, sha256(content).hexdigest(), ctx.settings["checkpoint_sha256"],
                ctx.segmentation["manifest_sha256"],
                gate_config["bank_sha256"], gate_config.get("calibrated_hard_distance_threshold"),
                gate_config.get("minimum_dark_border_fraction"), ctx.settings.get("localization_policy"))
    try:
        if st.session_state.get("ct_input_id") != identity:
            for state_key in ("ct_llm_explanation", "ct_llm_error", "ct_gradcam", "ct_gradcam_error"):
                st.session_state.pop(state_key, None)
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
                if gate is None:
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
        st.markdown("**Tier 2 and Tier 3 · Accepted** — Both continue to prediction after appearance checks. When a private similarity bank is configured, the result also shows whether the similarity score passed or is in the caution range. Without that bank, similarity is reported as unavailable. This check does not establish medical accuracy.")
    if chosen:
        handle_input(ctx, *chosen)
    else:
        st.session_state.pop("ct_result", None)
        st.session_state.pop("ct_input_id", None)
