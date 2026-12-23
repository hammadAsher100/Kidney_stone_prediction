"""Evidence-grounded, optional natural-language explanations for CT predictions."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .config import CLASSES
from .preprocessing import app_tensor

OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def classifier_gradcam(image: Image.Image, classifier, category: str) -> Image.Image:
    """Return a Grad-CAM overlay for the selected classifier logit.

    This is a model-sensitivity visualization, not a lesion segmentation or
    proof that a highlighted image feature medically explains the prediction.
    """
    model = classifier.model
    target = getattr(model, "layer4", None)
    if target is None or category not in CLASSES:
        raise ValueError("Grad-CAM is unavailable for this classifier architecture.")
    activations: list[torch.Tensor] = []
    hook = target.register_forward_hook(lambda _module, _inputs, output: activations.append(output))
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            tensor = app_tensor(image, classifier.preprocessing).unsqueeze(0).requires_grad_(True)
            logits = model(tensor)
            if logits.ndim != 2 or logits.shape[0] != 1 or not activations:
                raise ValueError("Classifier returned an unsupported Grad-CAM output.")
            activation = activations[-1]
            gradient, = torch.autograd.grad(logits[0, CLASSES.index(category)], activation)
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
            if not torch.isfinite(cam).all() or float(cam.max().detach()) <= 1e-8:
                raise ValueError("Classifier Grad-CAM had no finite positive activation.")
            cam = F.interpolate(cam, size=(image.height, image.width), mode="bilinear", align_corners=False)[0, 0]
            cam = cam.detach().cpu().numpy().astype(np.float32)
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)

    cam -= float(cam.min())
    peak = float(cam.max())
    if peak <= 1e-8:
        raise ValueError("Classifier Grad-CAM was empty.")
    cam = np.clip(cam / peak, 0.0, 1.0)
    # A warm, semi-transparent map keeps the original CT visible.
    heat = np.zeros((*cam.shape, 3), dtype=np.float32)
    heat[..., 0] = np.clip(cam * 2.0, 0.0, 1.0)
    heat[..., 1] = np.clip((cam - 0.35) * 1.5, 0.0, 1.0)
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    alpha = (cam[..., None] * 0.62).astype(np.float32)
    overlay = np.clip(base * (1.0 - alpha) + heat * 255.0 * alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay, mode="RGB")


def openrouter_api_key(workspace: Path) -> str | None:
    """Read the key from process env, Streamlit secrets, or the local .env."""
    names = ("OPENROUTER_API_KEY", "OPEN_ROUTER_API_KEY", "OPEN_ROUTER-API-KEY")
    for name in names:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip().strip("\"'")
    try:
        import streamlit as st
        for name in names:
            value = st.secrets.get(name)
            if value and str(value).strip():
                return str(value).strip().strip("\"'")
    except (ImportError, FileNotFoundError, RuntimeError):
        pass
    env_file = workspace / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            name, value = stripped.split("=", 1)
            if name.strip() in names and value.strip():
                return value.strip().strip("\"'")
    return None


def concise_llm_explanation(facts: dict, api_key: str) -> str:
    """Ask a text-only model to summarize supplied inference facts, not an image."""
    system = (
        "Explain a computer-vision model output using only the supplied JSON facts. "
        "Return exactly four concise bullet points labelled Why, Where, How, and Limit. "
        "Do not diagnose, infer anatomy, claim a lesion is present, or invent visual evidence. "
        "Say the classifier score is not calibrated confidence. If no mask exists, say so. "
        "A Grad-CAM map (if mentioned) indicates classifier sensitivity, not a lesion boundary. "
        "The mask is a model output and is not independently medically verified."
    )
    body = json.dumps({
        "model": OPENROUTER_MODEL,
        "temperature": 0,
        "reasoning": {"effort": "minimal"},
        "max_tokens": 900,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(facts, separators=(",", ":"))},
        ],
    }).encode("utf-8")
    request = Request(OPENROUTER_URL, data=body, method="POST", headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://kidneystoneprediction.streamlit.app",
        "X-Title": "Kidney CT Analyzer",
    })
    with urlopen(request, timeout=25) as response:
        payload = json.loads(response.read(256 * 1024 + 1).decode("utf-8"))
    text = payload["choices"][0]["message"]["content"]
    if not isinstance(text, str) or not text.strip() or len(text) > 1800:
        raise ValueError("OpenRouter returned an invalid explanation.")
    normalized = text.casefold()
    if any(label.casefold() not in normalized for label in ("Why", "Where", "How", "Limit")):
        raise ValueError("OpenRouter did not return the requested explanation sections.")
    return text.strip()
