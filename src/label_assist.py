"""Pre-label outfit photos with Qwen3-VL boxes + SAM masks.

For each image, Qwen3-VL is asked for one box per garment, SAM turns each box into a
mask, and the result is saved two ways:

  * a PNG index mask per image (pixel value = class index from the config), and
  * one COCO JSON file with polygons, which CVAT and Roboflow both import.

The masks are only a starting point: every mask is corrected by hand afterwards.

Usage (Colab, T4):
    python -m src.label_assist --images /content/drive/MyDrive/libaas-vision/data/raw \
        --out /content/drive/MyDrive/libaas-vision/data/prelabels --limit 20
"""

import argparse
import json
import time
import re
from pathlib import Path

import cv2
import numpy as np

from src.config import load_config

from src.classes import GARMENTS, PAINT_ORDER  # noqa: E402  (re-exported for other modules)

# Words the VLM may use, mapped to our classes (eastern and western garments).
SYNONYMS = {
    # upper body
    "kameez": "upper", "kurta": "upper", "kurti": "upper", "tunic": "upper", "shirt": "upper",
    "tshirt": "upper", "top": "upper", "blouse": "upper", "sweater": "upper",
    "hoodie": "upper", "jacket": "upper", "coat": "upper", "blazer": "upper", "upper": "upper",
    # lower body
    "shalwar": "lower", "salwar": "lower", "trousers": "lower", "trouser": "lower",
    "pants": "lower", "pajama": "lower", "churidar": "lower", "capri": "lower",
    "jeans": "lower", "skirt": "lower", "shorts": "lower", "leggings": "lower",
    "palazzo": "lower", "lower": "lower",
    # one piece
    "dress": "dress", "frock": "dress", "gown": "dress", "maxi": "dress", "abaya": "dress",
    "jumpsuit": "dress",
    # draped
    "dupatta": "dupatta", "scarf": "dupatta", "shawl": "dupatta", "stole": "dupatta",
    "chunri": "dupatta", "hijab": "dupatta",
    # feet
    "footwear": "footwear", "shoes": "footwear", "shoe": "footwear", "sandals": "footwear",
    "sandal": "footwear", "khussa": "footwear", "heels": "footwear", "slippers": "footwear",
    "sneakers": "footwear", "boots": "footwear",
}

PROMPT = (
    "This photo shows a person's outfit, which may be eastern (Pakistani) or western. "
    "Locate each garment: upper (kameez, kurta, shirt, t-shirt, top or jacket), "
    "lower (shalwar, trousers, jeans, skirt or shorts), dress (a one-piece dress or frock), "
    "dupatta (dupatta, scarf or shawl) and footwear. Skip any garment that is not visible; "
    "use dress instead of upper and lower for one-piece garments. "
    "Give one box per garment; if both shoes are visible, give one box covering both. "
    'Answer only with JSON: [{"label": "kurta", "bbox_2d": [x1, y1, x2, y2]}, ...]'
)


# ---------------------------------------------------------------------------
# Pure helpers (no model needed, unit-tested)
# ---------------------------------------------------------------------------

def normalise_label(label):
    """Map a free-text VLM label to one of GARMENTS, or None."""
    words = re.findall(r"[a-z]+", str(label).lower())
    for word in words:
        if word in SYNONYMS:
            return SYNONYMS[word]
    return None


def parse_boxes(text, width, height, coord_scale=1000):
    """Parse the VLM's JSON answer into [(garment, [x1, y1, x2, y2]), ...] in pixels.

    Qwen3-VL gives coordinates on a 0..coord_scale grid relative to the image.
    Pass coord_scale=None if the model returns absolute pixels.
    """
    match = re.search(r"\[.*\]", text, flags=re.S)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []

    boxes = []
    for item in items:
        if not isinstance(item, dict):
            continue
        garment = normalise_label(item.get("label", ""))
        box = item.get("bbox_2d") or item.get("bbox")
        if garment is None or not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in box)
        except (TypeError, ValueError):
            continue
        if coord_scale:
            x1, x2 = x1 / coord_scale * width, x2 / coord_scale * width
            y1, y2 = y1 / coord_scale * height, y2 / coord_scale * height
        x1, x2 = sorted((max(0.0, min(x1, width - 1)), max(0.0, min(x2, width - 1))))
        y1, y2 = sorted((max(0.0, min(y1, height - 1)), max(0.0, min(y2, height - 1))))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        boxes.append((garment, [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]))
    return boxes


def masks_to_index(masks, shape, classes):
    """Combine {garment: bool mask} into one uint8 index mask (0 = background)."""
    index = np.zeros(shape[:2], dtype=np.uint8)
    for garment in PAINT_ORDER:
        if garment in masks:
            index[masks[garment]] = classes.index(garment)
    return index


def mask_to_polygons(mask, min_area=50, epsilon=1.5):
    """Outer contours of a bool mask as flat [x1, y1, x2, y2, ...] lists (COCO style)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        contour = cv2.approxPolyDP(contour, epsilon, True)
        if len(contour) >= 3:
            polygons.append(contour.reshape(-1).astype(float).tolist())
    return polygons


class CocoWriter:
    """Collect images and polygon annotations into one COCO JSON file."""

    def __init__(self, classes):
        self.categories = [{"id": i, "name": name} for i, name in enumerate(classes) if i > 0]
        self.cat_ids = {c["name"]: c["id"] for c in self.categories}
        self.images, self.annotations = [], []

    def add(self, file_name, width, height, masks):
        image_id = len(self.images) + 1
        self.images.append({"id": image_id, "file_name": file_name,
                            "width": width, "height": height})
        for garment, mask in masks.items():
            polygons = mask_to_polygons(mask)
            if not polygons:
                continue
            ys, xs = np.nonzero(mask)
            self.annotations.append({
                "id": len(self.annotations) + 1,
                "image_id": image_id,
                "category_id": self.cat_ids[garment],
                "segmentation": polygons,
                "area": float(mask.sum()),
                "bbox": [float(xs.min()), float(ys.min()),
                         float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)],
                "iscrowd": 0,
            })

    def save(self, path):
        data = {"images": self.images, "annotations": self.annotations,
                "categories": self.categories}
        Path(path).write_text(json.dumps(data), encoding="utf-8")


# ---------------------------------------------------------------------------
# Models (loaded lazily so the helpers above import without torch)
# ---------------------------------------------------------------------------

class GarmentBoxer:
    """Qwen3-VL: image -> garment boxes."""

    def __init__(self, model_name, device="cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        # half precision on any GPU ("cuda", "cuda:0", "cuda:1"...): 4B params = ~8 GB, fits a
        # 15 GB T4; T4 has no bf16. Full float32 (~16 GB) only on a CPU.
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name, dtype=dtype, device_map=device)
        self.model.eval()

    def raw_answer(self, image_rgb, prompt=PROMPT, max_new_tokens=256):
        import torch
        from PIL import Image

        messages = [{"role": "user", "content": [
            {"type": "image", "image": Image.fromarray(image_rgb)},
            {"type": "text", "text": prompt},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

    def boxes(self, image_rgb):
        h, w = image_rgb.shape[:2]
        return parse_boxes(self.raw_answer(image_rgb), w, h)


class BoxSegmenter:
    """SAM: image + box -> mask."""

    def __init__(self, checkpoint, model_type="vit_b", device="cuda"):
        from segment_anything import SamPredictor, sam_model_registry

        sam = sam_model_registry[model_type](checkpoint=checkpoint).to(device)
        self.predictor = SamPredictor(sam)

    def masks(self, image_rgb, boxes):
        """Return {garment: bool mask}; several boxes of one garment are merged."""
        self.predictor.set_image(image_rgb)
        out = {}
        for garment, box in boxes:
            mask, _, _ = self.predictor.predict(box=np.array(box), multimask_output=False)
            mask = mask[0].astype(bool)
            out[garment] = out[garment] | mask if garment in out else mask
        return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--images", default=cfg["paths"]["raw_images"])
    parser.add_argument("--out", default=str(Path(cfg["paths"]["drive_root"]) / "data" / "prelabels"))
    parser.add_argument("--limit", type=int, default=None, help="only the first N images")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--minutes", type=float, default=None,
                        help="stop labelling after this many minutes (rerun to continue)")
    parser.add_argument("--shard", default=None,
                        help="K/N: label only every N-th photo starting at K (0-based), so N "
                             "processes on N GPUs can share one folder without clashing")
    args = parser.parse_args()

    classes = cfg["classes"]
    out_dir = Path(args.out)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if args.limit:
        paths = paths[:args.limit]
    suffix = ""
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        paths, suffix = paths[k::n], f"_shard{k}"

    boxer = GarmentBoxer(cfg["models"]["vlm"], device=args.device)
    segmenter = BoxSegmenter(cfg["models"]["sam_checkpoint"], cfg["models"]["sam_type"],
                             device=args.device)
    coco = CocoWriter(classes)
    log = []

    # every shard keeps its own skipped list; photos skipped by any of them stay skipped
    skipped_file = out_dir / f"skipped{suffix}.txt"
    skipped = skipped_file.read_text(encoding="utf-8").split() if skipped_file.exists() else []
    seen_skipped = {n for f in out_dir.glob("skipped*.txt")
                    for n in f.read_text(encoding="utf-8").split()}
    deadline = time.time() + args.minutes * 60 if args.minutes else None
    for i, path in enumerate(paths, 1):
        mask_path = out_dir / "masks" / f"{path.stem}.png"
        if mask_path.exists() or path.name in seen_skipped:   # done in an earlier session
            continue
        if deadline and time.time() > deadline:
            print(f"Time limit reached after {args.minutes:g} minutes; rerun to continue.")
            break
        bgr = cv2.imread(str(path))
        if bgr is None:
            print(f"[{i}/{len(paths)}] skip unreadable {path.name}")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        answer = boxer.raw_answer(rgb)
        boxes = parse_boxes(answer, rgb.shape[1], rgb.shape[0])
        masks = segmenter.masks(rgb, boxes) if boxes else {}
        if not any(g in masks for g in ("upper", "dress")):
            # no main garment (e.g. a jewellery close-up): writing an all-background mask
            # would teach the student wrong things, so the photo is left out
            skipped.append(path.name)
            print(f"[{i}/{len(paths)}] {path.name}: no outfit found, skipped")
            continue

        cv2.imwrite(str(mask_path), masks_to_index(masks, rgb.shape, classes))
        coco.add(path.name, rgb.shape[1], rgb.shape[0], masks)
        log.append({"file": path.name, "answer": answer, "boxes": boxes})
        print(f"[{i}/{len(paths)}] {path.name}: {', '.join(g for g, _ in boxes) or 'no boxes'}")

    coco.save(out_dir / f"annotations_coco{suffix}.json")
    (out_dir / f"vlm_answers{suffix}.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    skipped_file.write_text("".join(s + "\n" for s in skipped), encoding="utf-8")
    print(f"Saved {len(log)} pre-labels to {out_dir} ({len(skipped)} photos without an outfit)")


if __name__ == "__main__":
    main()
