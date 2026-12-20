"""Shop the look: find catalogue products similar to a garment cut out of a photo.

Each Fashion Product Images item is described by
  * a colour signature: a 3D LAB histogram of the product pixels (the white studio
    background is ignored), compared with histogram intersection, and
  * a shape/texture signature: our own CNN's pooled features when its weights exist,
    otherwise HOG (cosine similarity).
Search is restricted to products of the same garment class (upper, lower, ...), so a kameez
crop is matched against tops, kurtas and tunics only. The index is built once and cached.

    python -m src.shop build            # index the catalogue (a few minutes on a CPU)
    python -m src.shop query crop.jpg --garment upper
    python -m src.shop eval             # precision@k on held-out products, with ablation
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from src.garment_classifier import (ARTICLE_TO_TYPE, TYPE_GROUPS, hog_features, prepare)

GARMENT_OF_TYPE = {t: g for g, group in TYPE_GROUPS.items() for t in group}
LAB_BINS = (4, 6, 6)


def product_mask(bgr, white=235):
    """Pixels that are not the white studio background (or the white fill of our crops)."""
    m = ~(bgr.min(axis=2) >= white)
    return m if m.sum() > 30 else np.ones(bgr.shape[:2], bool)


def colour_signature(bgr, mask=None):
    mask = product_mask(bgr) if mask is None else mask
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    h = cv2.calcHist([lab], [0, 1, 2], mask.astype(np.uint8), list(LAB_BINS),
                     [0, 256, 0, 256, 0, 256]).ravel()
    return (h / max(h.sum(), 1)).astype(np.float32)


class ShapeEncoder:
    """Our CNN's pooled features if trained weights exist, else HOG."""

    def __init__(self, cnn=None):
        self.cnn = cnn
        self.name = "cnn" if cnn is not None else "hog"

    def __call__(self, bgr):
        if self.cnn is None:
            f = hog_features(bgr)
        else:
            import torch
            with torch.no_grad():
                x = prepare(bgr).unsqueeze(0)
                f = self.cnn.pool(self.cnn.features(x)).flatten().numpy()
        return (f / (np.linalg.norm(f) + 1e-8)).astype(np.float32)


def read_catalogue(styles_csv, image_dir):
    """[(path, garment, type, name, colour)] for products of our types."""
    out = []
    with open(styles_csv, encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader); n = len(header)
        for row in reader:
            if len(row) < n:
                continue
            rec = dict(zip(header, row[:n - 1] + [",".join(row[n - 1:])]))
            t = ARTICLE_TO_TYPE.get(rec.get("articleType", "").strip())
            path = Path(image_dir) / f"{rec['id']}.jpg"
            if t and path.exists():
                out.append((str(path), GARMENT_OF_TYPE[t], t, rec.get("productDisplayName", ""),
                            rec.get("baseColour", "")))
    return out


def build_index(catalogue, encoder, per_garment=3000, seed=0):
    """Encode up to `per_garment` products of each garment class."""
    rng = np.random.default_rng(seed)
    chosen = []
    for g in TYPE_GROUPS:
        items = [c for c in catalogue if c[1] == g]
        if len(items) > per_garment:
            items = [items[i] for i in rng.choice(len(items), per_garment, replace=False)]
        chosen += items
    colours, shapes, meta = [], [], []
    for path, g, t, name, colour in chosen:
        img = cv2.imread(path)
        if img is None:
            continue
        colours.append(colour_signature(img)); shapes.append(encoder(img))
        meta.append((path, g, t, name, colour))
    return {"colour": np.stack(colours), "shape": np.stack(shapes),
            "meta": np.array(meta, dtype=object), "encoder": encoder.name}


def save_index(index, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, colour=index["colour"], shape=index["shape"],
                        meta=index["meta"], encoder=index["encoder"])


def load_index(path):
    d = np.load(path, allow_pickle=True)
    return {"colour": d["colour"], "shape": d["shape"], "meta": d["meta"],
            "encoder": str(d["encoder"])}


def search(index, crop_bgr, encoder, garment=None, k=6, colour_weight=0.6):
    """Top-k products: [(score, colour_sim, shape_sim, path, type, name, colour)]."""
    keep = np.ones(len(index["meta"]), bool)
    if garment is not None:
        keep = np.array([m[1] == garment for m in index["meta"]])
        if not keep.any():
            return []
    c = colour_signature(crop_bgr)
    colour_sim = np.minimum(index["colour"][keep], c).sum(axis=1)       # histogram intersection
    shape_sim = index["shape"][keep] @ encoder(crop_bgr)
    shape_sim = (shape_sim + 1) / 2 if encoder.name == "cnn" else shape_sim
    score = colour_weight * colour_sim + (1 - colour_weight) * shape_sim
    order = np.argsort(-score)[:k]
    meta = index["meta"][keep]
    return [(float(score[i]), float(colour_sim[i]), float(shape_sim[i]), meta[i][0], meta[i][2],
             meta[i][3], meta[i][4]) for i in order]


def evaluate(index, catalogue, encoder, n=300, k=5, seed=1):
    """Precision@k on products not in the index: does a hit share the query's type, and its
    catalogue colour? Run for colour only, shape only and the combination (ablation)."""
    indexed = {m[0] for m in index["meta"]}
    pool = [c for c in catalogue if c[0] not in indexed and c[4]]
    rng = np.random.default_rng(seed)
    queries = [pool[i] for i in rng.choice(len(pool), min(n, len(pool)), replace=False)]
    rows = []
    for label, w in [("colour only", 1.0), ("shape only", 0.0), ("colour + shape", 0.6)]:
        type_hits = colour_hits = both = 0
        for path, g, t, _, colour in queries:
            img = cv2.imread(path)
            res = search(index, img, encoder, garment=g, k=k, colour_weight=w)
            type_hits += sum(r[4] == t for r in res)
            colour_hits += sum(r[6] == colour for r in res)
            both += sum(r[4] == t and r[6] == colour for r in res)
        total = k * len(queries)
        rows.append({"features": label, "encoder": encoder.name, "queries": len(queries), "k": k,
                     "type_p@k": round(type_hits / total, 3),
                     "colour_p@k": round(colour_hits / total, 3),
                     "type_and_colour_p@k": round(both / total, 3)})
    return rows


def default_index_path(cfg):
    return Path(cfg["paths"]["drive_root"]) / "data" / "shop_index.npz"


def main():
    from src.config import load_config
    from src.garment_classifier import load_cnn
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--per-garment", type=int, default=3000)
    q = sub.add_parser("query"); q.add_argument("image"); q.add_argument("--garment")
    e = sub.add_parser("eval"); e.add_argument("--n", type=int, default=300)
    args = parser.parse_args()
    cnn = load_cnn(cfg["models"]["classifier_weights"]) if Path(
        cfg["models"]["classifier_weights"]).exists() else None
    encoder = ShapeEncoder(cnn)
    path = default_index_path(cfg)
    if args.cmd == "build":
        fpi = Path(cfg["paths"]["fashion_product_images"])
        cat = read_catalogue(fpi / "styles.csv", fpi / "images")
        index = build_index(cat, encoder, args.per_garment)
        save_index(index, path)
        print(f"Indexed {len(index['meta'])} products with {encoder.name} features -> {path}")
    elif args.cmd == "eval":
        from src.evaluate import write_csv
        index = load_index(path)
        fpi = Path(cfg["paths"]["fashion_product_images"])
        cat = read_catalogue(fpi / "styles.csv", fpi / "images")
        rows = evaluate(index, cat, ShapeEncoder(cnn if index["encoder"] == "cnn" else None),
                        n=args.n)
        for r in rows:
            print(r)
        write_csv(Path(__file__).resolve().parents[1] / "results" / "shop_retrieval.csv", rows)
    else:
        index = load_index(path)
        for r in search(index, cv2.imread(args.image), ShapeEncoder(cnn if index["encoder"] == "cnn"
                                                                    else None), args.garment):
            print(f"{r[0]:.3f}  {r[4]:<12} {r[6]:<10} {r[5]}")


if __name__ == "__main__":
    main()
