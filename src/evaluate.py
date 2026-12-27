"""Evaluation on the held-out test split.

* seg:  per-class IoU, mIoU and pixel accuracy, accumulated over all test images through
        one confusion matrix (so images count by their pixels).
* attr: garment type and pattern accuracy and macro-F1 against hand labels, for our CNN
        and (optionally) Qwen3-VL zero-shot tags; colour agreement with hand labels.
* speed: seconds per image and FPS for each approach on the current device (run once on
        the Colab T4 and once on CPU; rows are merged into results/speed.csv).

Hand labels for attributes: data/attribute_labels.csv with columns
    filename, garment, type, pattern, colour
(one row per visible garment; colour is the main colour name from src.attributes).

Usage:
    python -m src.evaluate seg  --approach A B     # results/segmentation.csv
    python -m src.evaluate attr --approach A --vlm # results/attributes.csv
    python -m src.evaluate speed --approach A B --device cpu
"""

import platform
import time

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from src.config import REPO_ROOT, load_config


# ---------------------------------------------------------------------------
# Segmentation metrics
# ---------------------------------------------------------------------------

def confusion_matrix(pred, target, n_classes):
    """n x n matrix, rows = ground truth, columns = prediction."""
    pred, target = np.asarray(pred).ravel(), np.asarray(target).ravel()
    valid = (target >= 0) & (target < n_classes)
    idx = target[valid].astype(np.int64) * n_classes + pred[valid].astype(np.int64)
    return np.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def seg_metrics(cm, classes):
    """IoU per class, mIoU (over classes present in ground truth or prediction) and
    pixel accuracy, from a confusion matrix."""
    cm = cm.astype(np.float64)
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    garment_iou = iou[1:]
    return {
        "iou": {c: (None if np.isnan(v) else float(v)) for c, v in zip(classes, iou)},
        "miou": float(np.nanmean(iou)) if np.any(union > 0) else 0.0,
        "miou_garments": float(np.nanmean(garment_iou)) if np.any(~np.isnan(garment_iou)) else 0.0,
        "pixel_accuracy": float(inter.sum() / max(cm.sum(), 1)),
    }


def load_gt(mask_path, shape):
    """Ground-truth index mask resized (nearest) to the prediction's shape."""
    gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(mask_path)
    if gt.shape != tuple(shape):
        gt = cv2.resize(gt, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return gt


def evaluate_segmentation(approach, names, image_dir, mask_dir, models, cfg, per_image=None):
    """Run one approach over the listed images. Returns (metrics, per-image rows)."""
    from src.pipeline import run_pipeline
    from src.classes import merge_lut
    classes = cfg["classes"]
    lut = merge_lut(cfg)
    n = len(classes)
    total = np.zeros((n, n), np.int64)
    rows = []
    for name in names:
        img = cv2.imread(str(Path(image_dir) / name))
        mask_path = Path(mask_dir) / f"{Path(name).stem}.png"
        if img is None or not mask_path.exists():
            print(f"skip {name}: image or mask missing")
            continue
        res = run_pipeline(img, approach, models=models, cfg=cfg, classify=False, image_id=name)
        gt = load_gt(mask_path, res["index"].shape)
        if lut is not None:                     # merged classes: score them as one
            gt = lut[gt]
        cm = confusion_matrix(res["index"], gt, n)
        total += cm
        m = seg_metrics(cm, classes)
        rows.append({"image": name, "approach": approach, "miou": m["miou"],
                     "pixel_accuracy": m["pixel_accuracy"], "seconds": res["record"]["seconds"],
                     **{f"iou_{c}": m["iou"][c] for c in classes}})
    return seg_metrics(total, classes), rows


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(v):
    return "" if v is None else round(v, 4)


# ---------------------------------------------------------------------------
# Attribute metrics
# ---------------------------------------------------------------------------

def label_metrics(y_true, y_pred):
    """Accuracy and macro-F1 for string labels. Pairs with no true label are skipped;
    a missing prediction (None) counts as wrong."""
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if t]
    if not pairs:
        return {"accuracy": None, "macro_f1": None, "n": 0}
    labels = sorted({t for t, _ in pairs})
    f1s = []
    for c in labels:
        tp = sum(1 for t, p in pairs if t == c and p == c)
        fp = sum(1 for t, p in pairs if t != c and p == c)
        fn = sum(1 for t, p in pairs if t == c and p != c)
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return {"accuracy": sum(t == p for t, p in pairs) / len(pairs),
            "macro_f1": float(np.mean(f1s)), "n": len(pairs)}


def colour_agreement(true_names, predicted_lists):
    """Share of garments whose hand colour is the predicted main colour (top-1) or any
    of the predicted dominant colours (top-k)."""
    pairs = [(t.strip().lower(), [p.lower() for p in preds])
             for t, preds in zip(true_names, predicted_lists) if t]
    if not pairs:
        return {"top1": None, "topk": None, "n": 0}
    return {"top1": sum(bool(p) and p[0] == t for t, p in pairs) / len(pairs),
            "topk": sum(t in p for t, p in pairs) / len(pairs), "n": len(pairs)}


def read_attribute_labels(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = {}
    for r in rows:
        labels.setdefault(r["filename"], {})[r["garment"].strip().lower()] = {
            k: (r.get(k) or "").strip().lower() or None for k in ("type", "pattern", "colour")}
    return labels


def evaluate_attributes(approach, labels, image_dir, models, cfg, boxer=None):
    """Collect predictions for every hand-labelled garment. Returns metric rows."""
    from src.pipeline import run_pipeline
    true = {"type": [], "pattern": [], "colour": []}
    cnn = {"type": [], "pattern": []}
    vlm = {"type": [], "pattern": []}
    colours = []
    for name, garments in labels.items():
        img = cv2.imread(str(Path(image_dir) / name))
        if img is None:
            print(f"skip {name}: image missing")
            continue
        res = run_pipeline(img, approach, models=models, cfg=cfg, image_id=name)
        found = {g["garment"]: g for g in res["record"]["garments"]}
        for garment, hand in garments.items():
            pred = found.get(garment, {})
            for k in true:
                true[k].append(hand[k])
            cnn["type"].append(pred.get("type"))
            cnn["pattern"].append(pred.get("pattern"))
            colours.append([c["name"] for c in pred.get("colours", [])])
            if boxer is not None:
                from src.attributes import vlm_tags
                tags = vlm_tags(boxer, res["crops"][garment], garment) \
                    if garment in res["crops"] else {"type": None, "pattern": None}
                vlm["type"].append(tags["type"])
                vlm["pattern"].append(tags["pattern"])

    rows = []
    sources = [("GarmentCNN (scratch)", cnn)] + ([("Qwen3-VL zero-shot", vlm)] if boxer else [])
    for model_name, preds in sources:
        for task in ("type", "pattern"):
            rows.append({"approach": approach, "model": model_name, "task": task,
                         **label_metrics(true[task], preds[task])})
    c = colour_agreement(true["colour"], colours)
    rows.append({"approach": approach, "model": "LAB k-means", "task": "colour",
                 "accuracy": c["top1"], "colour_topk": c["topk"], "n": c["n"]})
    return rows


def cmd_attr(args, cfg):
    from src.pipeline import Models
    labels = read_attribute_labels(REPO_ROOT / args.labels)
    split = set((REPO_ROOT / cfg["paths"]["splits"] / f"{args.split}.txt").read_text().split())
    labels = {k: v for k, v in labels.items() if k in split}
    models = Models(cfg)
    if models.cnn is None:
        print("Warning: classifier weights missing, type/pattern predictions will be empty")
    boxer = None
    if args.vlm:
        from src.label_assist import GarmentBoxer
        boxer = GarmentBoxer(cfg["models"]["vlm"])
    rows = []
    for approach in args.approach:
        rows += evaluate_attributes(approach, labels, cfg["paths"]["raw_images"], models, cfg, boxer)
    for r in rows:
        print(r)
    write_csv(REPO_ROOT / "results" / "attributes.csv", rows)


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------

def device_name(device):
    if device == "cuda":
        import torch
        return torch.cuda.get_device_name(0)
    return f"CPU ({platform.processor() or platform.machine()})"


def benchmark(approach, images, models, cfg, warmup=2, classify=True):
    """Time the full pipeline (pre-processing to JSON) per image.
    The first `warmup` runs are not timed (model loading, CUDA start-up)."""
    from src.pipeline import run_pipeline
    for img in images[:warmup]:
        run_pipeline(img, approach, models=models, cfg=cfg, classify=classify)
    times = []
    for img in images:
        t0 = time.perf_counter()
        run_pipeline(img, approach, models=models, cfg=cfg, classify=classify)
        times.append(time.perf_counter() - t0)
    times = np.array(times)
    return {"seconds_mean": float(times.mean()), "seconds_std": float(times.std()),
            "seconds_median": float(np.median(times)), "fps": float(1 / times.mean()),
            "images": len(times)}


def merge_rows_by_approach(path, new_rows):
    """Replace rows of the approaches in new_rows, keep rows of other approaches, so methods
    can be evaluated in separate runs (e.g. the GPU-only teacher on another machine)."""
    path = Path(path)
    old = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            old = list(csv.DictReader(f))
    done = {r["approach"] for r in new_rows}
    rows = [r for r in old if r["approach"] not in done] + new_rows
    fields = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader(); w.writerows(rows)
    return rows


def merge_speed_rows(path, new_rows):
    """Replace rows with the same approach + device, keep the others."""
    path = Path(path)
    old = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            old = list(csv.DictReader(f))
    keys = {(r["approach"], r["device"]) for r in new_rows}
    kept = [r for r in old if (r["approach"], r["device"]) not in keys]
    write_csv(path, kept + new_rows)
    return kept + new_rows


def cmd_speed(args, cfg):
    from src.pipeline import Models
    names, image_dir, _ = seg_data(cfg, args.data, args.split)
    images = [im for im in (cv2.imread(str(Path(image_dir) / n)) for n in names[:args.n])
              if im is not None]
    if not images:
        raise SystemExit("No test images found")
    models = Models(cfg, device=args.device)
    rows = []
    for approach in args.approach:
        try:
            r = benchmark(approach, images, models, cfg)
        except (FileNotFoundError, RuntimeError) as e:
            print(f"Skipping {approach}: {e}")
            continue
        rows.append({"approach": approach, "device": device_name(args.device),
                     **{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}})
        print(rows[-1])
    merge_speed_rows(REPO_ROOT / "results" / "speed.csv", rows)


def seg_data(cfg, data, split):
    """(image names, image dir, mask dir) for our outfit photos or the ATR set."""
    splits = REPO_ROOT / cfg["paths"]["splits"]
    if data in ("atr", "pk"):
        root = Path(cfg["paths"][data])
        return ((splits / data / f"{split}.txt").read_text().split(), root / "images",
                root / "masks")
    return ((splits / f"{split}.txt").read_text().split(), cfg["paths"]["raw_images"],
            cfg["paths"]["masks"])


def cmd_seg(args, cfg):
    from src.pipeline import Models
    names, image_dir, mask_dir = seg_data(cfg, args.data, args.split)
    if args.limit:
        names = names[:args.limit]
    models = Models(cfg)
    summary, per_image = [], []
    for approach in args.approach:
        try:
            m, rows = evaluate_segmentation(approach, names, image_dir, mask_dir, models, cfg)
        except (FileNotFoundError, RuntimeError) as e:     # untrained model / no GPU
            print(f"Skipping {approach}: {e}")
            continue
        per_image += rows
        summary.append({"approach": approach, "data": args.data, "split": args.split,
                        "images": len(rows),
                        "miou": _fmt(m["miou"]), "miou_garments": _fmt(m["miou_garments"]),
                        "pixel_accuracy": _fmt(m["pixel_accuracy"]),
                        **{f"iou_{c}": _fmt(v) for c, v in m["iou"].items()}})
        print(summary[-1])
    suffix = "" if args.data == "outfits" else f"_{args.data}"
    merge_rows_by_approach(REPO_ROOT / "results" / f"segmentation{suffix}.csv", summary)
    merge_rows_by_approach(REPO_ROOT / "results" / f"segmentation{suffix}_per_image.csv",
                           per_image)


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Evaluate the outfit decomposer")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("seg", help="segmentation metrics")
    p.add_argument("--approach", nargs="+", default=["A", "B"])
    p.add_argument("--split", default="test")
    p.add_argument("--data", default="outfits", choices=["outfits", "atr", "pk"])
    p.add_argument("--limit", type=int, default=None, help="only the first N test images")
    p = sub.add_parser("attr", help="attribute metrics against hand labels")
    p.add_argument("--approach", nargs="+", default=["A"])
    p.add_argument("--split", default="test")
    p.add_argument("--labels", default="data/attribute_labels.csv")
    p.add_argument("--vlm", action="store_true", help="also score Qwen3-VL zero-shot tags")
    p = sub.add_parser("speed", help="seconds per image and FPS")
    p.add_argument("--approach", nargs="+", default=["A", "B"])
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=20, help="number of images to time")
    p.add_argument("--data", default="outfits", choices=["outfits", "atr", "pk"])
    args = parser.parse_args()
    {"seg": cmd_seg, "attr": cmd_attr, "speed": cmd_speed}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
