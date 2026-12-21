"""Train the garment type/pattern classifiers from scratch on Fashion Product Images.

Trains (1) our GarmentCNN from random weights and (2) the HOG + linear SVM baseline,
then reports test accuracy and macro-F1 for both into results/classifier.csv.

Usage (Colab, T4):
    python -m src.train_classifier --fpi <drive>/data/fashion_product_images --epochs 30
"""

import argparse
import csv
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import REPO_ROOT, load_config
from src.garment_classifier import (IGNORE, PATTERNS, TYPES, GarmentCNN, GarmentDataset,
                                    classical_features, read_styles, split_items, train_svm)


def macro_f1(y_true, y_pred, n):
    f1s = []
    for c in range(n):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1s)) if f1s else 0.0


def scores(y_true, y_pred, n):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    keep = y_true != IGNORE
    y_true, y_pred = y_true[keep], y_pred[keep]
    if len(y_true) == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "n": 0}
    return {"accuracy": float((y_true == y_pred).mean()), "macro_f1": macro_f1(y_true, y_pred, n),
            "n": int(len(y_true))}


@torch.no_grad()
def cnn_predict(model, loader, device):
    model.eval()
    out = {"t": [], "p": [], "tt": [], "pt": []}
    for x, t, p in loader:
        lt, lp = model(x.to(device))
        out["t"] += lt.argmax(1).cpu().tolist()
        out["p"] += lp.argmax(1).cpu().tolist()
        out["tt"] += t.tolist()
        out["pt"] += p.tolist()
    return out


def cap_per_type(items, max_per_type, seed=0):
    """Keep at most `max_per_type` images of each type (balances classes, saves time)."""
    if not max_per_type:
        return items
    rng = np.random.default_rng(seed)
    out = []
    for t in sorted({i[1] for i in items}):
        group = [i for i in items if i[1] == t]
        keep = rng.permutation(len(group))[:max_per_type]
        out += [group[k] for k in sorted(keep)]
    return out


def train_cnn(train_items, val_items, out_path, epochs=30, batch=64, lr=2e-3, base=32,
              device=None, workers=2, pattern_weight=0.5, seed=42, resume=True):
    """Trains our CNN. Resumable: the full state is saved after every epoch to
    `<name>.last.pt`; rerunning continues from the last finished epoch."""
    torch.manual_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = GarmentCNN(base=base).to(device)

    counts = np.bincount([t for _, t, _ in train_items], minlength=len(TYPES)).astype(float)
    w = 1 / np.sqrt(np.maximum(counts, 1))
    type_loss = nn.CrossEntropyLoss(weight=torch.tensor(w / w.mean(), dtype=torch.float32,
                                                        device=device))
    pattern_loss = nn.CrossEntropyLoss(ignore_index=IGNORE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * max(1, -(-len(train_items) // batch)))

    train_dl = DataLoader(GarmentDataset(train_items, train=True), batch_size=batch,
                          shuffle=True, num_workers=workers)
    val_dl = DataLoader(GarmentDataset(val_items), batch_size=batch, num_workers=workers)

    best, start = -1.0, 1
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    last = out_path.with_name(out_path.stem + ".last.pt")
    if resume and last.exists():
        s = torch.load(last, map_location=device, weights_only=False)
        if s.get("types") == TYPES:
            model.load_state_dict(s["model"]); opt.load_state_dict(s["optimizer"])
            sched.load_state_dict(s["scheduler"]); best, start = s["best"], s["epoch"] + 1
            print(f"Resuming after epoch {s['epoch']} (best val macro-F1 {best:.3f})")
    for epoch in range(start, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x, t, p in train_dl:
            x, t, p = x.to(device), t.to(device), p.to(device)
            lt, lp = model(x)
            loss = type_loss(lt, t)
            if (p != IGNORE).any():
                loss = loss + pattern_weight * pattern_loss(lp, p)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(x)
        pred = cnn_predict(model, val_dl, device)
        val = scores(pred["tt"], pred["t"], len(TYPES))["macro_f1"]
        flag = ""
        if val > best:
            best, flag = val, " *"
            torch.save({"model": model.state_dict(), "base": base, "types": TYPES,
                        "patterns": PATTERNS, "epoch": epoch}, out_path)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "epoch": epoch, "best": best,
                    "types": TYPES}, last)
        print(f"epoch {epoch:3d}  loss {total / len(train_items):.3f}  "
              f"val type macro-F1 {val:.3f}  {time.time() - t0:.0f}s{flag}", flush=True)
    return best


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fpi", default=cfg["paths"]["fashion_product_images"],
                        help="folder with styles.csv and images/")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--svm-max", type=int, default=6000,
                        help="max training images for the SVM (HOG features are large)")
    parser.add_argument("--max-per-type", type=int, default=2500,
                        help="cap images per type (0 = no cap)")
    parser.add_argument("--out", default=cfg["models"]["classifier_weights"])
    parser.add_argument("--fresh", action="store_true", help="ignore saved training state")
    parser.add_argument("--skip-train", action="store_true",
                        help="use the saved CNN checkpoint; only evaluate and fit the SVM")
    args = parser.parse_args()

    fpi = Path(args.fpi)
    items = cap_per_type(read_styles(fpi / "styles.csv", fpi / "images"), args.max_per_type)
    train_items, val_items, test_items = split_items(items)
    print(f"{len(items)} usable images: train {len(train_items)}, val {len(val_items)}, "
          f"test {len(test_items)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.skip_train:
        train_cnn(train_items, val_items, args.out, epochs=args.epochs, batch=args.batch,
                  workers=args.workers, device=device, resume=not args.fresh)
    model = GarmentCNN()
    model.load_state_dict(torch.load(args.out, map_location=device)["model"])
    model.to(device)
    pred = cnn_predict(model, DataLoader(GarmentDataset(test_items), batch_size=args.batch,
                                         num_workers=args.workers), device)

    rng = np.random.default_rng(0)
    svm_items = [train_items[i] for i in rng.permutation(len(train_items))[:args.svm_max]]
    rows = [
        {"model": "GarmentCNN (scratch)", "task": "type", **scores(pred["tt"], pred["t"], len(TYPES))},
        {"model": "GarmentCNN (scratch)", "task": "pattern",
         **scores(pred["pt"], pred["p"], len(PATTERNS))},
    ]
    import cv2
    test_feats = np.array([classical_features(cv2.imread(i[0])) for i in test_items])
    for task, li, n in (("type", 1, len(TYPES)), ("pattern", 2, len(PATTERNS))):
        clf = train_svm(svm_items, li)
        y_pred = clf.predict(test_feats)
        rows.append({"model": "HOG + SVM", "task": task,
                     **scores([i[li] for i in test_items], y_pred, n)})
        with open(Path(args.out).with_name(f"hog_svm_{task}.pkl"), "wb") as f:
            pickle.dump(clf, f)

    out_csv = REPO_ROOT / "results" / "classifier.csv"
    out_csv.parent.mkdir(exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "task", "accuracy", "macro_f1", "n"])
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['model']:22s} {r['task']:8s} acc {r['accuracy']:.3f}  "
              f"macro-F1 {r['macro_f1']:.3f}  (n={r['n']})")


if __name__ == "__main__":
    main()
