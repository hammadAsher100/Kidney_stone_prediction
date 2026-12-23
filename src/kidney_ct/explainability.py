"""Evidence-grounded, optional natural-language explanations for CT predictions."""

from __future__ import annotations

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .config import CLASSES
from .preprocessing import app_tensor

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
