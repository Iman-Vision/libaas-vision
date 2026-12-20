"""Download the ATR human-parsing dataset and convert it to our garment classes.

ATR (Liang et al., "Deep Human Parsing with Active Template Regression", TPAMI 2015):
17,706 photos of people with a pixel mask of 18 labels, mostly western clothing.
Source: the public Hugging Face copy `mattmdjaga/human_parsing_dataset` (~800 MB).
Licence: research use only; it is used here to train our own U-Net from scratch and is
not redistributed.

Output:
    <out>/images/atr_00000.jpg ...
    <out>/masks/atr_00000.png ...      (pixel value = our class index, src/classes.py)
    data/splits/atr/train.txt, val.txt, test.txt   (80 / 10 / 10, fixed seed)

Usage:
    python -m src.download_atr --out <drive or local>/data/atr
"""

import argparse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from src.classes import CLASSES
from src.config import REPO_ROOT, load_config

REPO = "mattmdjaga/human_parsing_dataset"
FILES = ["data/train-00000-of-00002-f3a663f7140ee7fd.parquet",
         "data/train-00001-of-00002-74610e243c32d5d6.parquet"]

ATR_LABELS = ["Background", "Hat", "Hair", "Sunglasses", "Upper-clothes", "Skirt", "Pants",
              "Dress", "Belt", "Left-shoe", "Right-shoe", "Face", "Left-leg", "Right-leg",
              "Left-arm", "Right-arm", "Bag", "Scarf"]

# ATR label -> our class name (everything else, including skin and hair, is background).
ATR_TO_OURS = {
    "Upper-clothes": "upper",
    "Skirt": "lower", "Pants": "lower",
    "Dress": "dress",
    "Scarf": "dupatta",
    "Left-shoe": "footwear", "Right-shoe": "footwear",
}


def label_lut(classes=CLASSES):
    lut = np.zeros(256, np.uint8)
    for i, name in enumerate(ATR_LABELS):
        if name in ATR_TO_OURS:
            lut[i] = classes.index(ATR_TO_OURS[name])
    return lut


def convert_mask(atr_mask, lut):
    return lut[atr_mask]


def download(cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for f in FILES:
        dest = cache_dir / Path(f).name
        if not dest.exists():
            url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{f}"
            print(f"Downloading {url}")
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(dest)
        out.append(dest)
    return out


def _decode(data, flags):
    return cv2.imdecode(np.frombuffer(data, np.uint8), flags)


def unpack(parquet_paths, out_dir, lut, limit=None):
    import pyarrow.parquet as pq

    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    names, n = [], 0
    for path in parquet_paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            for row in batch.to_pylist():
                if limit and n >= limit:
                    return names
                img = _decode(row["image"]["bytes"], cv2.IMREAD_COLOR)
                mask = _decode(row["mask"]["bytes"], cv2.IMREAD_UNCHANGED)
                if img is None or mask is None:
                    continue
                if mask.ndim == 3:
                    mask = mask[..., 0]
                name = f"atr_{n:05d}"
                cv2.imwrite(str(out_dir / "images" / f"{name}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(out_dir / "masks" / f"{name}.png"), convert_mask(mask, lut))
                names.append(f"{name}.jpg")
                n += 1
    return names


def write_splits(names, split_dir, ratios=(0.8, 0.1, 0.1), seed=42):
    idx = np.random.default_rng(seed).permutation(len(names))
    a = int(ratios[0] * len(names))
    b = a + int(ratios[1] * len(names))
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    parts = {"train": idx[:a], "val": idx[a:b], "test": idx[b:]}
    for split, ids in parts.items():
        (split_dir / f"{split}.txt").write_text(
            "".join(names[i] + "\n" for i in sorted(ids)), encoding="utf-8")
    return {s: len(v) for s, v in parts.items()}


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=cfg["paths"]["atr"])
    parser.add_argument("--cache", default=None, help="where to keep the parquet files")
    parser.add_argument("--limit", type=int, default=None, help="only the first N images")
    args = parser.parse_args()

    cache = args.cache or str(Path(args.out).parent / "atr_download")
    names = unpack(download(cache), args.out, label_lut(), limit=args.limit)
    sizes = write_splits(names, REPO_ROOT / cfg["paths"]["splits"] / "atr")
    print(f"Converted {len(names)} ATR images to {args.out}; splits {sizes}")


if __name__ == "__main__":
    main()
