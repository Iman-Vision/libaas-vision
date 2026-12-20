"""Attribute extraction per garment.

1. Dominant colours: k-means in CIE LAB over the garment's pixels, each cluster mapped
   to the nearest named colour (names follow the Fashion Product Images `baseColour`
   labels, so the attribute stage can be checked against them).
2. Type and pattern: our own CNN (src/garment_classifier.py, trained from scratch).
3. Qwen3-VL zero-shot tags for the same labels, used only for comparison with our CNN.
"""

import json
import re

import cv2
import numpy as np

# Named colours (RGB). Names match Fashion Product Images baseColour values. A name can
# have several reference shades so wide hue families (blue, green, grey) are covered.
COLOUR_NAMES = {
    "Black": (20, 20, 20), "White": (245, 245, 245), "Off White": (235, 228, 210),
    "Cream": (240, 225, 185), "Grey": [(128, 128, 128), (90, 90, 90), (170, 170, 170)], "Silver": (192, 192, 196),
    "Red": (200, 30, 40), "Maroon": (115, 20, 35), "Pink": [(240, 140, 170), (220, 90, 140)],
    "Magenta": (200, 30, 130), "Peach": (250, 190, 150), "Orange": (240, 120, 30),
    "Rust": (170, 70, 30), "Mustard": (210, 165, 30), "Yellow": (245, 220, 50),
    "Gold": (200, 160, 70), "Beige": (215, 195, 160), "Brown": (110, 70, 40),
    "Olive": (110, 115, 40), "Green": [(40, 140, 60), (100, 170, 80)], "Sea Green": (60, 170, 130),
    "Teal": (0, 120, 120), "Turquoise Blue": (40, 190, 200),
    "Blue": [(40, 80, 200), (30, 120, 200), (100, 150, 220)],
    "Navy Blue": (25, 35, 90), "Purple": [(110, 40, 140), (150, 80, 180)], "Lavender": (185, 160, 220),
}


def _to_lab(rgb_uint8):
    """RGB uint8 (N, 3) -> CIE LAB float (L 0..100, a/b about -128..127)."""
    arr = np.asarray(rgb_uint8, np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(-1, 3)


_NAMES, _SHADES = [], []
for _name, _rgb in COLOUR_NAMES.items():
    for _shade in (_rgb if isinstance(_rgb, list) else [_rgb]):
        _NAMES.append(_name)
        _SHADES.append(_shade)
_PALETTE_LAB = _to_lab(np.array(_SHADES, np.uint8))


def name_colour(rgb):
    """Nearest named colour to an RGB triple (Euclidean distance in LAB, i.e. CIE76)."""
    lab = _to_lab(np.array([rgb], np.uint8))[0]
    return _NAMES[int(np.linalg.norm(_PALETTE_LAB - lab, axis=1).argmin())]


def dominant_colours(image, mask, k=3, max_samples=20000, min_pixels=50, seed=0,
                     merge_delta_e=12.0):
    """Dominant colours of the pixels under `mask` in a BGR image.

    Returns [{"name", "hex", "rgb", "share"}] sorted by share. Clusters closer than
    `merge_delta_e` in LAB are merged first (k-means splits flat colours on noise), and
    clusters that map to the same colour name are merged too.
    """
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).reshape(-1, 3)
    pix = rgb[mask.reshape(-1).astype(bool)]
    if len(pix) < min_pixels:
        return []
    rng = np.random.default_rng(seed)
    if len(pix) > max_samples:
        pix = pix[rng.choice(len(pix), max_samples, replace=False)]
    lab = _to_lab(pix)
    k = min(k, len(np.unique(pix, axis=0)))
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    _, labels, centres = cv2.kmeans(lab, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    # merge near-identical clusters into the larger one
    sizes = np.bincount(labels, minlength=k)
    for a in np.argsort(sizes):
        for b in np.argsort(-sizes):
            if a != b and sizes[b] >= sizes[a] and sizes[a] > 0 and \
                    np.linalg.norm(centres[a] - centres[b]) < merge_delta_e:
                labels[labels == a] = b
                sizes[b] += sizes[a]
                sizes[a] = 0
                break

    merged = {}
    for c in range(k):
        members = pix[labels == c]
        if len(members) == 0:
            continue
        mean_rgb = members.mean(axis=0)
        name = name_colour(np.round(mean_rgb).astype(np.uint8))
        entry = merged.setdefault(name, {"n": 0, "sum": np.zeros(3)})
        entry["n"] += len(members)
        entry["sum"] += mean_rgb * len(members)

    out = []
    for name, e in merged.items():
        r, g, b = (int(round(v)) for v in e["sum"] / e["n"])
        out.append({"name": name, "hex": f"#{r:02x}{g:02x}{b:02x}", "rgb": [r, g, b],
                    "share": round(e["n"] / len(pix), 3)})
    return sorted(out, key=lambda d: d["share"], reverse=True)


def garment_colours(image, index, classes, k=3):
    """Dominant colours for every garment present in an index mask."""
    return {g: dominant_colours(image, index == i, k=k)
            for i, g in enumerate(classes) if i > 0 and (index == i).any()}


# ---------------------------------------------------------------------------
# Qwen3-VL zero-shot tags (comparison only; pretrained, not our model)
# ---------------------------------------------------------------------------

def vlm_tag_prompt(garment):
    from src.garment_classifier import PATTERNS, TYPE_GROUPS
    types = list(TYPE_GROUPS.get(garment, {})) or ["unknown"]
    from src.classes import display_name
    return (f"This image shows the {display_name(garment)} from an outfit (eastern or western). "
            f"Choose its type from: {', '.join(types)}. "
            f"Choose its pattern from: {', '.join(PATTERNS)}. "
            'Answer only with JSON: {"type": "...", "pattern": "..."}')


def parse_vlm_tags(text, garment):
    """Parse the VLM answer; labels outside the allowed lists become None."""
    from src.garment_classifier import PATTERNS, TYPE_GROUPS
    match = re.search(r"\{.*?\}", text, flags=re.S)
    data = {}
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = {}
    types = TYPE_GROUPS.get(garment, {})

    def pick(value, allowed):
        v = str(value or "").strip().lower()
        for a in allowed:
            if v == a.lower():
                return a
        for a in allowed:                    # e.g. "kurta" matches "kurta" in "a kurta"
            if any(part and part in v for part in a.lower().split("/")):
                return a
        return None

    return {"type": pick(data.get("type"), types), "pattern": pick(data.get("pattern"), PATTERNS)}


def vlm_tags(boxer, crop_bgr, garment):
    """Zero-shot type/pattern for one garment crop with a loaded
    src.label_assist.GarmentBoxer (Qwen3-VL)."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    answer = boxer.raw_answer(rgb, prompt=vlm_tag_prompt(garment), max_new_tokens=64)
    return parse_vlm_tags(answer, garment)
