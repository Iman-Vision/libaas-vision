"""Grad-CAM for our GarmentCNN, implemented from the paper (no external library).

Selvaraju et al., Grad-CAM (ICCV 2017): weight each channel of the last conv layer's
activations by the spatial mean of the class score's gradient, sum, ReLU, normalise.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.garment_classifier import GARMENT_TYPES, INPUT_SIZE, PATTERNS, TYPES, prepare


def _target_layer(model):
    # last ReLU of the last conv block (before its max-pool): highest-level spatial map
    return model.features[-1][-2]


def gradcam(model, crop_bgr, head="type", class_idx=None, garment=None):
    """Heatmap (float32 in [0, 1], size of the crop) for one class of one head.

    head: "type" or "pattern". class_idx: None = the predicted class (restricted to the
    garment's types when `garment` is given). Returns (heatmap, class name).
    """
    store = {}

    def fwd_hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = _target_layer(model).register_forward_hook(fwd_hook)
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        x = prepare(crop_bgr)[None].to(device).requires_grad_(False)
        with torch.enable_grad():
            type_logits, pattern_logits = model(x)
            logits = (type_logits if head == "type" else pattern_logits)[0]
            if class_idx is None:
                scores = logits.detach().clone()
                if head == "type" and garment in GARMENT_TYPES:
                    mask = torch.full_like(scores, float("-inf"))
                    mask[GARMENT_TYPES[garment]] = 0
                    scores = scores + mask
                class_idx = int(scores.argmax())
            model.zero_grad(set_to_none=True)
            logits[class_idx].backward()
    finally:
        handle.remove()
        model.train(was_training)

    act, grad = store["act"][0], store["grad"][0]          # C x h x w
    weights = grad.mean(dim=(1, 2))
    cam = F.relu((weights[:, None, None] * act).sum(0)).detach()
    cam = F.interpolate(cam[None, None], size=INPUT_SIZE, mode="bilinear",
                        align_corners=False)[0, 0].cpu().numpy()
    cam = _unletterbox(cam, crop_bgr.shape[:2])
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()
    name = (TYPES if head == "type" else PATTERNS)[class_idx]
    return cam.astype(np.float32), name


def _unletterbox(cam, shape):
    """Undo prepare()'s aspect-preserving padding, then resize to the crop size."""
    th, tw = INPUT_SIZE
    h, w = shape
    s = min(th / h, tw / w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    top, left = (th - nh) // 2, (tw - nw) // 2
    return cv2.resize(cam[top:top + nh, left:left + nw], (w, h), interpolation=cv2.INTER_LINEAR)


def overlay_heatmap(crop_bgr, cam, alpha=0.45):
    """Blend a JET-coloured heatmap over the crop (BGR uint8)."""
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(crop_bgr, 1 - alpha, heat, alpha, 0)
