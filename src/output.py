"""Output stage: coloured overlay, per-garment crops and one JSON record per outfit."""

import json

import cv2
import numpy as np

from src.classes import display_name

# Overlay colour per class (BGR); background is not drawn.
CLASS_COLOURS = {
    "upper": (60, 76, 231),      # red
    "lower": (219, 152, 52),     # blue
    "dress": (182, 89, 155),     # purple
    "dupatta": (113, 204, 46),   # green
    "footwear": (15, 196, 241),  # yellow
}


def overlay(image, index, classes, alpha=0.5, outline=True):
    """Blend class colours over the image; optionally draw each garment's outline."""
    out = image.copy()
    colour_layer = image.copy()
    for i, name in enumerate(classes):
        if i == 0 or name not in CLASS_COLOURS:
            continue
        colour_layer[index == i] = CLASS_COLOURS[name]
    garment = index > 0
    out[garment] = cv2.addWeighted(image, 1 - alpha, colour_layer, alpha, 0)[garment]
    if outline:
        for i, name in enumerate(classes):
            if i == 0 or name not in CLASS_COLOURS:
                continue
            contours, _ = cv2.findContours((index == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, CLASS_COLOURS[name], 2)
    return out


def legend(classes, height=28, width=150):
    """Small legend image (BGR) with one swatch per garment class."""
    names = [c for c in classes[1:] if c in CLASS_COLOURS]
    img = np.full((height * len(names), width, 3), 255, np.uint8)
    for k, name in enumerate(names):
        y = k * height
        cv2.rectangle(img, (6, y + 6), (26, y + height - 6), CLASS_COLOURS[name], -1)
        cv2.putText(img, display_name(name), (34, y + height - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (30, 30, 30), 1, cv2.LINE_AA)
    return img


def mask_box(mask, pad=4):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    h, w = mask.shape
    return (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(w, int(xs.max()) + 1 + pad), min(h, int(ys.max()) + 1 + pad))


def garment_crops(image, index, classes, background=(255, 255, 255)):
    """Per-garment crops: {garment: (crop BGR with other pixels whitened, box)}."""
    crops = {}
    for i, name in enumerate(classes):
        if i == 0:
            continue
        m = index == i
        box = mask_box(m)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        crop = image[y1:y2, x1:x2].copy()
        crop[~m[y1:y2, x1:x2]] = background
        crops[name] = (crop, box)
    return crops


def outfit_record(index, classes, colours=None, tags=None, approach=None, image_id=None,
                  seconds=None, style=None):
    """One JSON-serialisable record per outfit.

    colours: {garment: [colour dicts]} from src.attributes.garment_colours
    tags:    {garment: {"type", "type_conf", "pattern", ...}} from the classifier
    """
    total = index.size
    garments = []
    for i, name in enumerate(classes):
        if i == 0:
            continue
        m = index == i
        if not m.any():
            continue
        entry = {"garment": name, "label": display_name(name, style),
                 "area_share": round(float(m.sum()) / total, 4),
                 "box": list(mask_box(m, pad=0))}
        if colours and name in colours:
            entry["colours"] = colours[name]
        if tags and name in tags:
            entry.update(tags[name])
        garments.append(entry)
    record = {"image": image_id, "approach": approach, "style": style, "garments": garments}
    if seconds is not None:
        record["seconds"] = round(seconds, 3)
    return record


def to_json(record, path=None):
    text = json.dumps(record, indent=2)
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    return text


def catalogue_entry(record):
    """Readable product listing from an outfit record, e.g.
    'Eastern outfit, 3 pieces: Maroon kameez (kurta, printed); Cream shalwar; Gold dupatta.
     Colours: Maroon, Gold, Cream.'"""
    garments = record.get("garments", [])
    if not garments:
        return "No garments found."
    pieces, colours = [], []
    for g in garments:
        cols = [c["name"] for c in g.get("colours", [])]
        colours += [c for c in cols if c not in colours]
        text = f'{cols[0]} {g.get("label", g["garment"])}' if cols else g.get("label", g["garment"])
        details = [d for d in (g.get("type"), g.get("pattern")) if d]
        if details:
            text += f' ({", ".join(details)})'
        pieces.append(text)
    style = record.get("style")
    n_clothes = sum(g["garment"] != "footwear" for g in garments)
    head = f"{style} outfit" if style else "Outfit"
    return (f"{head}, {n_clothes}-piece: " + "; ".join(pieces) + ". "
            f"Colours: {', '.join(colours)}.")
