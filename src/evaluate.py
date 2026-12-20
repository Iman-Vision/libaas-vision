"""Evaluation: segmentation metrics on the held-out test split.

Per-class IoU, mIoU and pixel accuracy, accumulated over all test images through one
confusion matrix (so large and small images count by their pixels).

Usage:
    python -m src.evaluate seg --approach A B          # writes results/segmentation.csv
"""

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
    classes = cfg["classes"]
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


def cmd_seg(args, cfg):
    from src.pipeline import Models
    names = (REPO_ROOT / cfg["paths"]["splits"] / f"{args.split}.txt").read_text().split()
    models = Models(cfg)
    summary, per_image = [], []
    for approach in args.approach:
        m, rows = evaluate_segmentation(approach, names, cfg["paths"]["raw_images"],
                                        cfg["paths"]["masks"], models, cfg)
        per_image += rows
        summary.append({"approach": approach, "split": args.split, "images": len(rows),
                        "miou": _fmt(m["miou"]), "miou_garments": _fmt(m["miou_garments"]),
                        "pixel_accuracy": _fmt(m["pixel_accuracy"]),
                        **{f"iou_{c}": _fmt(v) for c, v in m["iou"].items()}})
        print(summary[-1])
    write_csv(REPO_ROOT / "results" / "segmentation.csv", summary)
    write_csv(REPO_ROOT / "results" / "segmentation_per_image.csv", per_image)


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Evaluate the outfit decomposer")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("seg", help="segmentation metrics")
    p.add_argument("--approach", nargs="+", default=["A", "B"])
    p.add_argument("--split", default="test")
    args = parser.parse_args()
    {"seg": cmd_seg}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
