"""Noisy Student step: our own U-Net labels unlabelled Pakistani photos.

The trained model (teacher, here our v4 U-Net, itself trained from scratch) predicts a mask
for each photo the VLM never labelled. Only pixels it is confident about are kept; the rest
are marked IGNORE (255) so the next student does not learn from them. Photos where the
model is unsure overall, or that show no full outfit, are dropped.

    python -m src.pseudo_label --download 10000 --threshold 0.7

Writes <paths.pk_pseudo>/images, /masks and list.txt (one file name per line). Photos in
the Pakistani val/test splits, or already labelled by the VLM teacher, are never used, so
there is no leakage into evaluation.
"""

import argparse
import concurrent.futures as cf
import time
from pathlib import Path

import cv2
import numpy as np

from src.config import REPO_ROOT, load_config
from src.download_pk import TOTAL, fetch, labelled_ids, sample_ids

IGNORE = 255


def pseudo_mask(probs, threshold, background=0):
    """Argmax mask with low-confidence pixels set to IGNORE, plus quality numbers."""
    conf = probs.max(0)
    mask = probs.argmax(0).astype(np.uint8)
    fg = mask != background
    stats = {
        "fg_share": float(fg.mean()),
        "fg_conf": float(conf[fg].mean()) if fg.any() else 0.0,
        "kept": float((conf >= threshold).mean()),
    }
    mask[conf < threshold] = IGNORE
    return mask, stats


def keep_photo(stats, min_fg=0.05, min_fg_conf=0.8):
    """A usable pseudo label shows a person-sized outfit the model is sure about."""
    return stats["fg_share"] >= min_fg and stats["fg_conf"] >= min_fg_conf


def excluded_names(cfg):
    """Pakistani photos that must not be pseudo-labelled: VLM-labelled ones and the whole
    val/test split (evaluation), plus photos the VLM teacher found without an outfit."""
    pk = Path(cfg["paths"]["pk"])
    out = {f"pk_{i:05d}.jpg" for i in labelled_ids(pk / "masks")}
    for s in ("train", "val", "test"):
        f = REPO_ROOT / cfg["paths"]["splits"] / "pk" / f"{s}.txt"
        if f.exists():
            out |= set(f.read_text(encoding="utf-8").split())
    for f in pk.glob("skipped*.txt"):
        out |= {n if n.endswith(".jpg") else f"{n}.jpg" for n in f.read_text().split()}
    return out


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", type=int, default=TOTAL,
                        help="draw this many photos from the dataset (labelled ones skipped)")
    parser.add_argument("--threshold", type=float, default=0.7,
                        help="keep a pixel only if the model is at least this sure")
    parser.add_argument("--min-fg-conf", type=float, default=0.8)
    parser.add_argument("--weights", nargs="+", default=[cfg["models"]["unet_weights"]],
                        help="one or more U-Nets; several are averaged (a stronger teacher)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    import torch
    from src.classes import merge_lut
    from src.seg_unet import load_model, predict_probs

    out = Path(cfg["paths"]["pk_pseudo"])
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    skip = excluded_names(cfg)
    ids = [i for i in sample_ids(args.download) if f"pk_{i:05d}.jpg" not in skip]
    if args.limit:
        ids = ids[:args.limit]
    with cf.ThreadPoolExecutor(16) as ex:
        ok = sum(ex.map(lambda i: fetch(i, out / "images"), ids))
    print(f"{ok}/{len(ids)} unlabelled photos ready (excluded {len(skip)} labelled/val/test)",
          flush=True)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    models = [load_model(w, device=device) for w in args.weights]
    lut = merge_lut(cfg)
    kept, t0 = [], time.time()
    with torch.no_grad():
        for n, i in enumerate(ids, 1):
            name = f"pk_{i:05d}.jpg"
            img = cv2.imread(str(out / "images" / name))
            if img is None:
                continue
            probs = predict_probs(img, models, flip=True)
            mask, stats = pseudo_mask(probs, args.threshold)
            if lut is not None:
                mask = lut[mask]
            if keep_photo(stats, min_fg_conf=args.min_fg_conf):
                cv2.imwrite(str(out / "masks" / f"pk_{i:05d}.png"), mask)
                kept.append(name)
            if n % 500 == 0:
                print(f"[{n}/{len(ids)}] kept {len(kept)}  ({time.time() - t0:.0f}s)", flush=True)
    (out / "list.txt").write_text("".join(k + "\n" for k in kept), encoding="utf-8")
    print(f"Pseudo-labelled {len(kept)} of {len(ids)} photos (threshold {args.threshold})")


if __name__ == "__main__":
    main()
