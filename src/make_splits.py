"""Brand-aware 70/15/15 train/val/test split.

Every brand goes into exactly one split, so no brand appears in both train and test
(photos of one brand share models, backdrops and lighting, which would leak).
Images with no brand (e.g. team photos) are treated as their own one-image groups.

Reads data/metadata.csv (columns: filename, source, brand, lighting, pose) and writes
data/splits/train.txt, val.txt, test.txt with one filename per line.

Usage:
    python -m src.make_splits                      # all images in metadata.csv
    python -m src.make_splits --masks <drive>/data/masks   # only images that have a mask
"""

import argparse
import csv
import random
from pathlib import Path

from src.config import REPO_ROOT, load_config

SPLITS = ("train", "val", "test")


def read_metadata(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_by_brand(rows):
    """Return {group key: [filenames]}; brandless images get one group each."""
    groups = {}
    for row in rows:
        brand = (row.get("brand") or "").strip().lower()
        key = f"brand:{brand}" if brand else f"image:{row['filename']}"
        groups.setdefault(key, []).append(row["filename"])
    return groups


def split_groups(groups, ratios, seed=42):
    """Assign whole groups to splits, largest first, to whichever split is furthest
    below its target size. Returns {split: sorted [filenames]}."""
    total = sum(len(v) for v in groups.values())
    targets = {s: ratios[s] * total for s in SPLITS}
    out = {s: [] for s in SPLITS}

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)            # random tie-breaking among equal sizes
    keys.sort(key=lambda k: len(groups[k]), reverse=True)

    for key in keys:
        split = max(SPLITS, key=lambda s: (targets[s] - len(out[s])) / targets[s] if targets[s] else -1)
        out[split].extend(groups[key])
    return {s: sorted(v) for s, v in out.items()}


def check_no_leak(splits, groups):
    owner = {}
    for key, files in groups.items():
        for f in files:
            owner[f] = key
    seen = {}
    for split, files in splits.items():
        for f in files:
            seen.setdefault(owner[f], set()).add(split)
    leaks = [k for k, s in seen.items() if len(s) > 1]
    if leaks:
        raise AssertionError(f"Groups in more than one split: {leaks}")


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--metadata", default=str(REPO_ROOT / cfg["paths"]["metadata"]))
    parser.add_argument("--out", default=str(REPO_ROOT / cfg["paths"]["splits"]))
    parser.add_argument("--masks", default=None,
                        help="only keep images that have <stem>.png in this folder")
    args = parser.parse_args()

    rows = read_metadata(args.metadata)
    if args.masks:
        have = {p.stem for p in Path(args.masks).glob("*.png")}
        dropped = [r["filename"] for r in rows if Path(r["filename"]).stem not in have]
        rows = [r for r in rows if Path(r["filename"]).stem in have]
        if dropped:
            print(f"Skipped {len(dropped)} images without masks")

    groups = group_by_brand(rows)
    splits = split_groups(groups, cfg["split"], seed=cfg["split"]["seed"])
    check_no_leak(splits, groups)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(rows)
    for split, files in splits.items():
        (out_dir / f"{split}.txt").write_text("".join(f + "\n" for f in files), encoding="utf-8")
        brands = {k for k, v in groups.items() if v[0] in set(files) and k.startswith("brand:")}
        print(f"{split:5s}: {len(files):4d} images ({len(files) / max(total, 1):.0%}), "
              f"{len(brands)} brands")


if __name__ == "__main__":
    main()
