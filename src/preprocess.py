"""Pre-processing: resize, bilateral filter, CLAHE on the LAB L channel.

All functions take and return BGR uint8 images (OpenCV convention).
"""

import cv2
import numpy as np

DEFAULTS = {
    "max_side": 768,
    "bilateral": {"d": 9, "sigma_color": 75, "sigma_space": 75},
    "clahe": {"clip_limit": 2.0, "tile_grid": 8},
}


def resize_max_side(image, max_side=768):
    """Shrink so the longer side is at most max_side (never upscales).
    Returns (image, scale) where scale = new / old."""
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (round(w * scale), round(h * scale)),
                           interpolation=cv2.INTER_AREA)
    return image, scale


def bilateral(image, d=9, sigma_color=75, sigma_space=75):
    """Edge-preserving smoothing: removes noise and fabric texture, keeps garment edges."""
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def clahe_lab(image, clip_limit=2.0, tile_grid=8):
    """Even out lighting by CLAHE on the L channel only, so colours (a, b) are unchanged."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def enhance(image, cfg=None):
    """Resize, bilateral filter, CLAHE. Returns (image, scale)."""
    cfg = {**DEFAULTS, **(cfg or {})}
    image, scale = resize_max_side(image, cfg["max_side"])
    image = bilateral(image, **cfg["bilateral"])
    image = clahe_lab(image, **cfg["clahe"])
    return image, scale


def preprocess(image, cfg=None):
    """Full pre-processing stage. Returns a dict with the enhanced image and its scale."""
    image, scale = enhance(image, cfg)
    return {"image": image, "scale": scale}
