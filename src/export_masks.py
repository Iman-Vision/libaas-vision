"""Convert hand-corrected labelling exports into PNG index masks.

Output: one single-channel PNG per image, pixel value = class index from the config
(0 background, 1 upper, 2 lower, 3 dress, 4 dupatta, 5 footwear; see src/classes.py).

Supported inputs:
  * COCO JSON (CVAT "COCO 1.0" or Roboflow "COCO Segmentation"): polygons or RLE
  * CVAT "Segmentation mask 1.1": a folder with labelmap.txt and SegmentationClass/*.png

Usage:
    python -m src.export_masks coco  --src export/annotations.json --out data/masks
    python -m src.export_masks cvat  --src export_folder/          --out data/masks
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.config import load_config
from src.label_assist import PAINT_ORDER, normalise_label


# ---------------------------------------------------------------------------
# COCO
# ---------------------------------------------------------------------------

def rle_string_to_counts(s):
    """Decode a compressed COCO RLE string into run lengths (port of pycocotools)."""
    counts, p = [], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts


def rle_to_mask(rle, height, width):
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = rle_string_to_counts(counts)
    flat = np.zeros(height * width, dtype=bool)
    pos, value = 0, False
    for run in counts:
        if value:
            flat[pos:pos + run] = True
        pos += run
        value = not value
    return flat.reshape((width, height)).T  # COCO RLE is column-major


def polygons_to_mask(polygons, height, width):
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        pts = np.round(np.array(poly, dtype=float).reshape(-1, 2)).astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def annotation_to_mask(ann, height, width):
    seg = ann.get("segmentation")
    if isinstance(seg, list):
        return polygons_to_mask(seg, height, width)
    if isinstance(seg, dict):
        return rle_to_mask(seg, height, width)
    return np.zeros((height, width), dtype=bool)


def coco_to_index_masks(coco, classes):
    """Yield (file_name, index mask) for every image in a COCO dict."""
    cat_to_class = {}
    for cat in coco["categories"]:
        garment = cat["name"].lower() if cat["name"].lower() in classes else normalise_label(cat["name"])
        if garment:
            cat_to_class[cat["id"]] = garment

    by_image = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    for img in coco["images"]:
        h, w = img["height"], img["width"]
        per_class = {}
        for ann in by_image.get(img["id"], []):
            garment = cat_to_class.get(ann["category_id"])
            if garment is None or garment == "background":
                continue
            mask = annotation_to_mask(ann, h, w)
            per_class[garment] = per_class.get(garment, np.zeros((h, w), bool)) | mask
        index = np.zeros((h, w), dtype=np.uint8)
        for garment in PAINT_ORDER:
            if garment in per_class:
                index[per_class[garment]] = classes.index(garment)
        yield Path(img["file_name"]).name, index


# ---------------------------------------------------------------------------
# CVAT Segmentation mask 1.1
# ---------------------------------------------------------------------------

def read_labelmap(path):
    """labelmap.txt lines look like 'kameez:250,50,83::'. Returns {(r, g, b): name}."""
    colours = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, rgb = line.split(":")[:2]
        colours[tuple(int(v) for v in rgb.split(","))] = name.strip().lower()
    return colours


def colour_mask_to_index(bgr, colours, classes):
    index = np.zeros(bgr.shape[:2], dtype=np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    for colour, name in colours.items():
        garment = name if name in classes else normalise_label(name)
        if garment and garment != "background":
            index[np.all(rgb == colour, axis=-1)] = classes.index(garment)
    return index


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    cfg = load_config()
    classes = cfg["classes"]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("format", choices=["coco", "cvat"])
    parser.add_argument("--src", required=True, help="COCO JSON file or CVAT export folder")
    parser.add_argument("--out", default=cfg["paths"]["masks"])
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0

    if args.format == "coco":
        coco = json.loads(Path(args.src).read_text(encoding="utf-8"))
        for file_name, index in coco_to_index_masks(coco, classes):
            cv2.imwrite(str(out_dir / f"{Path(file_name).stem}.png"), index)
            n += 1
    else:
        src = Path(args.src)
        colours = read_labelmap(src / "labelmap.txt")
        for path in sorted((src / "SegmentationClass").glob("*.png")):
            index = colour_mask_to_index(cv2.imread(str(path)), colours, classes)
            cv2.imwrite(str(out_dir / path.name), index)
            n += 1

    print(f"Wrote {n} index masks to {out_dir}")


if __name__ == "__main__":
    main()
