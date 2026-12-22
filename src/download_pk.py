"""Download Pakistani brand outfit photos for the teacher to label.

Source: the Hugging Face dataset `mohummadmahad/pakistani_fashion_dataset` (about 10,000
photos collected from Pakistani fashion e-commerce sites, openrail licence on the collection;
the photos themselves belong to the brands, so they are used for research only and are never
committed or redistributed).

A fixed random sample (seed 42) is taken, so every machine downloads the same files (and a
larger --n contains every photo of a smaller one), and
data/splits/pk/{train,val,test}.txt (70/15/15) are written. The images carry no brand field, so
the split is random per photo: photos from one brand shoot can land in train and test, which
is stated as a limitation in the report.

    python -m src.download_pk --n 800            # images to <drive_root>/data/pk/images
    python -m src.download_pk --n 800 --splits-only
"""

import argparse
import concurrent.futures as cf
import urllib.request
from pathlib import Path

import numpy as np

from src.config import REPO_ROOT, load_config

DATASET = "mohummadmahad/pakistani_fashion_dataset"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/main/train/{{}}.jpg"
TOTAL = 10000                      # files are train/1.jpg ... train/10000.jpg


def sample_ids(n, seed=42, total=TOTAL):
    """The first n of one fixed shuffle: a bigger sample always contains a smaller one, so
    growing from 800 to 4000 photos reuses every label the teacher already made."""
    order = np.random.default_rng(seed).permutation(np.arange(1, total + 1))
    return sorted(int(i) for i in order[:n])


def split_names(names, ratios=(0.7, 0.15, 0.15), seed=42):
    order = np.random.default_rng(seed).permutation(len(names))
    a = int(round(ratios[0] * len(names)))
    b = a + int(round(ratios[1] * len(names)))
    pick = lambda idx: sorted(names[i] for i in idx)
    return {"train": pick(order[:a]), "val": pick(order[a:b]), "test": pick(order[b:])}


def labelled_ids(mask_dir):
    """Photo ids that already have a teacher mask (from an earlier run)."""
    mask_dir = Path(mask_dir)
    if not mask_dir.exists():
        return set()
    return {int(p.stem[3:]) for p in mask_dir.glob("pk_*.png") if p.stem[3:].isdigit()}


def fetch(i, out_dir):
    path = out_dir / f"pk_{i:05d}.jpg"
    if path.exists() and path.stat().st_size > 0:
        return True
    try:
        urllib.request.urlretrieve(URL.format(i), path)
        return True
    except Exception as e:
        print(f"failed {i}: {e}")
        return False


def grow_splits(names, old):
    """Keep every photo already in a split where it was (so the test set stays the same
    across runs and results stay comparable); split only the new photos 70/15/15."""
    placed = {n: s for s, files in old.items() for n in files}
    new = split_names([n for n in names if n not in placed])
    out = {s: [n for n in names if placed.get(n) == s] for s in ("train", "val", "test")}
    return {s: sorted(out[s] + new[s]) for s in out}


def write_splits(names, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    old = {s: (out_dir / f"{s}.txt").read_text(encoding="utf-8").split()
           for s in ("train", "val", "test") if (out_dir / f"{s}.txt").exists()}
    for split, files in grow_splits(names, old).items():
        (out_dir / f"{split}.txt").write_text("".join(f + "\n" for f in files), encoding="utf-8")
        print(f"{split:5s}: {len(files)} photos")


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=800)
    parser.add_argument("--splits-only", action="store_true")
    parser.add_argument("--masks", default=None,
                        help="write splits only for photos that have a teacher mask here")
    args = parser.parse_args()
    # always keep photos labelled in earlier runs, so no teacher label is ever wasted
    ids = sorted(set(sample_ids(args.n)) | labelled_ids(Path(cfg["paths"]["pk"]) / "masks"))
    names = [f"pk_{i:05d}.jpg" for i in ids]
    if not args.splits_only:
        out = Path(cfg["paths"]["pk"]) / "images"
        out.mkdir(parents=True, exist_ok=True)
        with cf.ThreadPoolExecutor(16) as ex:
            ok = sum(ex.map(lambda i: fetch(i, out), ids))
        print(f"Downloaded {ok}/{len(ids)} photos to {out}")
    if args.masks:
        have = {p.stem for p in Path(args.masks).glob("*.png")}
        names = [n for n in names if Path(n).stem in have]
        print(f"{len(names)} photos have a teacher mask")
    write_splits(names, REPO_ROOT / cfg["paths"]["splits"] / "pk")


if __name__ == "__main__":
    main()
