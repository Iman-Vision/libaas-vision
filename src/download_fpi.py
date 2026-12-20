"""Download Fashion Product Images (small) and unpack it into images/ + styles.csv.

Source: the public Hugging Face copy `ashraq/fashion-product-images-small` (two parquet
files, ~270 MB, no login needed) of the Kaggle dataset by Param Aggarwal.
Output layout matches the Kaggle version, which src/train_classifier.py reads:
    <out>/styles.csv
    <out>/images/<id>.jpg

By default only the article types our classifier uses are unpacked (--all for every one).

Usage:
    python -m src.download_fpi --out D:/data/fashion_product_images
"""

import argparse
import csv
import urllib.request
from pathlib import Path

from src.config import load_config

REPO = "ashraq/fashion-product-images-small"
FILES = ["data/train-00000-of-00002-6cff4c59f91661c3.parquet",
         "data/train-00001-of-00002-bb459e5ac5f01e71.parquet"]
COLUMNS = ["id", "gender", "masterCategory", "subCategory", "articleType", "baseColour",
           "season", "year", "usage", "productDisplayName"]


def download(cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in FILES:
        dest = cache_dir / Path(f).name
        if not dest.exists():
            url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{f}"
            print(f"Downloading {url}")
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(dest)
        paths.append(dest)
    return paths


def unpack(parquet_paths, out_dir, keep_types=None):
    import pyarrow.parquet as pq

    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_dir / "styles.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for path in parquet_paths:
            pf = pq.ParquetFile(path)
            for i in range(pf.num_row_groups):
                for row in pf.read_row_group(i).to_pylist():
                    if keep_types is not None and row["articleType"] not in keep_types:
                        continue
                    img = (row.get("image") or {}).get("bytes")
                    if not img:
                        continue
                    (out_dir / "images" / f"{row['id']}.jpg").write_bytes(img)
                    year = row["year"]
                    row["year"] = "" if year is None else int(year)
                    writer.writerow([row[c] if row[c] is not None else "" for c in COLUMNS])
                    n += 1
    return n


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=cfg["paths"]["fashion_product_images"])
    parser.add_argument("--cache", default=None, help="where to keep the parquet files")
    parser.add_argument("--all", action="store_true", help="unpack every article type")
    args = parser.parse_args()

    from src.garment_classifier import ARTICLE_TO_TYPE
    cache = args.cache or str(Path(args.out).parent / "fpi_download")
    paths = download(cache)
    n = unpack(paths, args.out, keep_types=None if args.all else set(ARTICLE_TO_TYPE))
    print(f"Unpacked {n} images to {args.out}")


if __name__ == "__main__":
    main()
