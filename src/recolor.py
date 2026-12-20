"""Texture-preserving garment recolouring ("show me this kameez in navy blue").

Works in CIE LAB: the garment's mean chroma (a, b) is moved to the target colour's chroma
and its lightness is shifted towards the target's, while every pixel keeps its offset from
the garment mean. Shading, folds and print therefore survive the colour change. The mask
edge is feathered so the new colour blends into the photo.
"""

import cv2
import numpy as np

from src.attributes import COLOUR_NAMES


def parse_colour(colour):
    """'#1a2b3c', a colour name from COLOUR_NAMES, or an (r, g, b) tuple -> (r, g, b)."""
    if isinstance(colour, (tuple, list)) and len(colour) == 3 and all(
            isinstance(v, (int, np.integer)) for v in colour):
        return tuple(int(v) for v in colour)
    s = str(colour).strip()
    if s.startswith("rgb"):                       # Gradio ColorPicker can return rgba(...)
        nums = [float(v) for v in s[s.index("(") + 1:s.index(")")].split(",")[:3]]
        return tuple(int(round(v)) for v in nums)
    if s.startswith("#") and len(s) in (4, 7):
        s = s[1:]
        if len(s) == 3:
            s = "".join(c * 2 for c in s)
        return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
    for name, rgb in COLOUR_NAMES.items():
        if name.lower() == s.lower():
            return tuple(rgb[0] if isinstance(rgb, list) else rgb)
    raise ValueError(f"Unknown colour {colour!r}")


def recolor(image, mask, colour, lightness=0.7, feather=7):
    """Recolour the masked garment of a BGR image. Returns a new BGR image.

    lightness: how far (0..1) the garment's mean lightness moves to the target's. Below 1
    keeps some of the original brightness, which looks more natural on dark or light fabric.
    """
    mask = mask.astype(bool)
    if not mask.any():
        return image.copy()
    r, g, b = parse_colour(colour)
    target = cv2.cvtColor(np.uint8([[[b, g, r]]]).astype(np.float32) / 255.0,
                          cv2.COLOR_BGR2LAB)[0, 0]
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    mean = lab[mask].mean(axis=0)
    shifted = lab.copy()
    shifted[..., 0] = lab[..., 0] + lightness * (target[0] - mean[0])
    shifted[..., 1] = lab[..., 1] + (target[1] - mean[1])
    shifted[..., 2] = lab[..., 2] + (target[2] - mean[2])
    shifted[..., 0] = np.clip(shifted[..., 0], 0, 100)
    out = cv2.cvtColor(shifted, cv2.COLOR_LAB2BGR)
    out = np.clip(out * 255.0, 0, 255)

    alpha = mask.astype(np.float32)
    if feather > 1:
        k = feather | 1
        alpha = cv2.GaussianBlur(alpha, (k, k), 0) * mask.astype(np.float32) + \
            cv2.GaussianBlur(alpha, (k, k), 0) * (~mask)
    alpha = alpha[..., None]
    blended = image.astype(np.float32) * (1 - alpha) + out * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)
