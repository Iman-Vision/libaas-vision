"""Train the student U-Net (approach B) from random weights.

Training/validation labels: a hand-corrected mask where one exists, otherwise the VLM
teacher's mask (Qwen3-VL + SAM, from src.label_assist). The test set is never used here;
it is scored against hand-checked masks only (src.evaluate).

Usage (Colab T4, or a laptop CPU with configs/local.yaml):
    python -m src.train_unet --epochs 150 --batch 8
    python -m src.train_unet --hand-only        # ignore teacher masks
    python -m src.train_unet --data atr         # public ATR photos only (western)
    python -m src.train_unet --data both        # ATR + our outfit photos (recommended)
    python -m src.train_unet --data atr,pk --init <weights>   # fine-tune on ATR + Pakistani photos
The best checkpoint (by validation mIoU) goes to the weights path in the config
(Drive, never git); the per-epoch history goes to results/unet_history.csv.

Resumable: after every epoch the full training state (model, optimiser, schedule, history) is
saved next to the weights as `<name>.last.pt`. If Colab's GPU is taken away mid-run, run the
same command again and training continues from the last finished epoch. Use --fresh to start
over, and --hours to stop cleanly before a known time limit.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from src.config import REPO_ROOT, load_config
from src.seg_unet import (CLASSES, OutfitDataset, SegLoss, UNet, class_pixel_counts,
                          class_weights_from_counts, count_parameters)


def confusion(pred, target, n):
    keep = target.view(-1) < n                  # skip IGNORE pixels
    idx = target.view(-1)[keep] * n + pred.view(-1)[keep]
    return torch.bincount(idx, minlength=n * n).view(n, n)


def miou_from_confusion(cm):
    cm = cm.double()
    inter = cm.diag()
    union = cm.sum(0) + cm.sum(1) - inter
    iou = inter / union.clamp(min=1)
    return iou, iou[union > 0].mean().item()


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    n = len(CLASSES)
    cm = torch.zeros(n, n, dtype=torch.long, device=device)
    total, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(train), torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=scaler is not None):
            logits = model(x)
            loss = loss_fn(logits.float(), y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        total += loss.item() * len(x)
        count += len(x)
        cm += confusion(logits.argmax(1), y, n)
    iou, miou = miou_from_confusion(cm)
    return total / max(count, 1), miou, iou.tolist()


def state_path(out_path):
    out_path = Path(out_path)
    return out_path.with_name(out_path.stem + ".last.pt")


def write_history(history, history_path):
    if not history_path or not history:
        return
    Path(history_path).parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def train(train_ds, val_ds, out_path, epochs=150, batch=8, lr=1e-3, base=32,
          device=None, workers=2, history_path=None, seed=42, patience=40, resume=True,
          hours=None, init=None, dice_weight=1.0, lovasz_weight=0.0):
    torch.manual_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = UNet(n_classes=len(CLASSES), base=base).to(device)
    if init:
        model.load_state_dict(torch.load(init, map_location=device, weights_only=False)["model"])
        print(f"U-Net fine-tuning from {init} (our own earlier weights)")
    print(f"U-Net: {count_parameters(model):,} parameters on {device}")

    weights = class_weights_from_counts(class_pixel_counts(train_ds)).to(device)
    loss_fn = SegLoss(weights, dice_weight=dice_weight, lovasz_weight=lovasz_weight)
    print(f"loss: CE + {dice_weight} x Dice + {lovasz_weight} x Lovasz")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    # two GPUs (e.g. Kaggle T4 x2): split each batch across both. The plain model is what
    # gets saved, so checkpoints look the same either way.
    runner = model
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        runner = torch.nn.DataParallel(model)
        print(f"Training on {torch.cuda.device_count()} GPUs")

    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=workers,
                          drop_last=len(train_ds) > batch)
    # several validation sets (e.g. western and Pakistani): each is scored on its own and the
    # best checkpoint is the one with the best MEAN, so neither group can be forgotten
    val_sets = val_ds if isinstance(val_ds, dict) else {"val": val_ds}
    val_dls = {k: DataLoader(v, batch_size=batch, num_workers=workers) for k, v in val_sets.items()}

    best, since_best, history, start = -1.0, 0, [], 1
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    last = state_path(out_path)
    if init:                       # a fine-tuning run keeps its own resume state
        last = last.with_name(last.stem.replace(".last", "") + ".finetune.last.pt")
    if resume and last.exists():
        s = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(s["model"])
        optimizer.load_state_dict(s["optimizer"])
        scheduler.load_state_dict(s["scheduler"])
        if scaler is not None and s.get("scaler"):
            scaler.load_state_dict(s["scaler"])
        best, since_best, history, start = s["best"], s["since_best"], s["history"], s["epoch"] + 1
        print(f"Resuming after epoch {s['epoch']} (best val mIoU so far {best:.3f})")
    deadline = time.time() + hours * 3600 if hours else None
    epoch_seconds = None
    for epoch in range(start, epochs + 1):
        if deadline and epoch_seconds and time.time() + epoch_seconds > deadline:
            print(f"Time budget reached; stopping after epoch {epoch - 1}. Rerun to continue.")
            break
        t0 = time.time()
        tr_loss, tr_miou, _ = run_epoch(runner, train_dl, loss_fn, device, optimizer, scaler)
        per_set = {k: run_epoch(runner, dl, loss_fn, device) for k, dl in val_dls.items()}
        va_loss = float(np.mean([r[0] for r in per_set.values()]))
        va_miou = float(np.mean([r[1] for r in per_set.values()]))
        va_iou = np.mean([r[2] for r in per_set.values()], axis=0).tolist()
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_miou": tr_miou,
                        "val_loss": va_loss, "val_miou": va_miou,
                        **({f"val_miou_{k}": r[1] for k, r in per_set.items()}
                           if len(per_set) > 1 else {}),
                        **{f"val_iou_{c}": v for c, v in zip(CLASSES, va_iou)}})
        flag = ""
        if va_miou > best:
            best, since_best, flag = va_miou, 0, " *"
            torch.save({"model": model.state_dict(), "classes": CLASSES, "base": base,
                        "epoch": epoch, "val_miou": va_miou}, out_path)
        else:
            since_best += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "epoch": epoch, "best": best, "since_best": since_best,
                    "history": history}, last)
        write_history(history, history_path)
        epoch_seconds = time.time() - t0
        groups = "  ".join(f"{k} {r[1]:.3f}" for k, r in per_set.items()) if len(per_set) > 1 else ""
        print(f"epoch {epoch:3d}  loss {tr_loss:.3f}/{va_loss:.3f}  "
              f"mIoU {tr_miou:.3f}/{va_miou:.3f}  {groups}  {epoch_seconds:.0f}s{flag}", flush=True)
        if since_best >= patience:
            print(f"No val improvement for {patience} epochs, stopping")
            break

    write_history(history, history_path)
    print(f"Best val mIoU {best:.3f}, saved to {out_path}")
    return best, history


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=32, help="U-Net base width")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default=cfg["models"]["unet_weights"])
    parser.add_argument("--hand-only", action="store_true",
                        help="train only on hand-corrected masks, not teacher labels")
    parser.add_argument("--data", default="both",
                        help="comma list of outfits, atr, pk (Pakistani brand photos with "
                             "teacher masks); 'both' means outfits,atr")
    parser.add_argument("--pk-repeat", type=int, default=5,
                        help="show each Pakistani photo this many times per epoch, so the few "
                             "hundred eastern photos are not drowned out by 14k ATR photos")
    parser.add_argument("--init", default=None,
                        help="start from these weights (fine-tuning) instead of random ones")
    parser.add_argument("--limit", type=int, default=None,
                        help="use at most N training images (quick runs on a CPU)")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore the saved training state and start from scratch")
    parser.add_argument("--hours", type=float, default=None,
                        help="stop cleanly before this many hours (rerun to continue)")
    parser.add_argument("--dice", type=float, default=1.0, help="Dice loss weight")
    parser.add_argument("--lovasz", type=float, default=0.0,
                        help="Lovasz-softmax loss weight (optimises IoU directly)")
    parser.add_argument("--edge-ignore", type=int, default=0,
                        help="px band around class edges not learned, on teacher/pseudo masks")
    parser.add_argument("--strong-aug", action="store_true",
                        help="Noisy Student input noise (blur, grey, noise, cutout)")
    parser.add_argument("--pseudo-repeat", type=int, default=1,
                        help="times each pseudo-labelled photo is shown per epoch")
    args = parser.parse_args()

    splits = REPO_ROOT / cfg["paths"]["splits"]
    from src.classes import merge_lut
    lut = merge_lut(cfg)
    if lut is not None:
        print("Merging classes:", cfg["merge_classes"])
    sources = {"both": ["outfits", "atr"]}.get(args.data, args.data.split(","))
    train_parts, val_parts = [], {}
    if "outfits" in sources:
        images = cfg["paths"]["raw_images"]
        masks = [cfg["paths"]["masks"]] + ([] if args.hand_only else [cfg["paths"]["teacher_masks"]])
        if (splits / "train.txt").exists():
            train_parts.append(OutfitDataset(splits / "train.txt", images, masks, train=True,
                                             lut=lut))
            val_parts["outfits"] = OutfitDataset(splits / "val.txt", images, masks, lut=lut)
        elif sources == ["outfits"]:
            raise SystemExit("No data/splits/train.txt yet: run src.make_splits first")
        else:
            print("No own outfit splits yet; skipping them")
    for name in ("atr", "pk"):
        if name not in sources:
            continue
        root = Path(cfg["paths"][name])
        teacher = name == "pk"              # machine-made masks: edges are unreliable
        ds = OutfitDataset(splits / name / "train.txt", root / "images", root / "masks",
                           train=True, cache=False, lut=lut, strong=args.strong_aug,
                           edge_ignore=args.edge_ignore if teacher else 0)
        train_parts += [ds] * (args.pk_repeat if name == "pk" else 1)
        val_parts[name] = OutfitDataset(splits / name / "val.txt", root / "images",
                                        root / "masks", cache=False, lut=lut)
    if "pseudo" in sources:              # photos labelled by our own model (Noisy Student)
        root = Path(cfg["paths"]["pk_pseudo"])
        listing = root / "list.txt"
        ds = OutfitDataset(listing, root / "images", root / "masks", train=True, cache=False,
                           lut=lut, strong=args.strong_aug, edge_ignore=args.edge_ignore)
        print(f"pseudo-labelled photos: {len(ds)}")
        train_parts += [ds] * args.pseudo_repeat
    if not train_parts:
        raise SystemExit(f"No training data for --data {args.data}")
    train_ds = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    if args.limit:
        rng = np.random.default_rng(0)
        train_ds = Subset(train_ds, rng.permutation(len(train_ds))[:args.limit].tolist())
        val_parts = {k: Subset(v, rng.permutation(len(v))[:max(50, args.limit // 8)].tolist())
                     for k, v in val_parts.items()}
    val_ds = next(iter(val_parts.values())) if len(val_parts) == 1 else val_parts
    print(f"train {len(train_ds)} images, val " +
          ", ".join(f"{k} {len(v)}" for k, v in val_parts.items()))
    train(train_ds, val_ds, args.out, epochs=args.epochs, batch=args.batch, lr=args.lr,
          base=args.base, workers=args.workers,
          history_path=REPO_ROOT / "results" / "unet_history.csv",
          resume=not args.fresh, hours=args.hours, init=args.init,
          dice_weight=args.dice, lovasz_weight=args.lovasz)


if __name__ == "__main__":
    main()
