"""Garment type and pattern classifiers, both trained from scratch.

* GarmentCNN: our own small CNN (random initial weights) with two heads, type and pattern.
* HOG + linear SVM: classical baseline for the same labels.

Training data: Fashion Product Images (small). Type labels come from `articleType`,
mapped to the types below; pattern labels come from keywords in `productDisplayName`
(the dataset has no pattern column), so images with no pattern keyword are ignored by
the pattern head.
"""

import csv
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

# Our type labels, grouped by the garment class they belong to, with the Fashion Product
# Images articleType values that map to each. Covers eastern and western clothing.
TYPE_GROUPS = {
    "upper": {
        "kurta": ["Kurtas", "Kurtis", "Kurta Sets"],
        "tunic": ["Tunics"],
        "top": ["Tops"],
        "shirt": ["Shirts"],
        "t-shirt": ["Tshirts"],
        "jacket": ["Jackets", "Blazers", "Sweatshirts", "Sweaters"],
    },
    "lower": {
        "shalwar": ["Salwar", "Patiala", "Salwar and Dupatta"],
        "churidar/leggings": ["Churidar", "Leggings", "Jeggings"],
        "trousers": ["Trousers", "Capris", "Track Pants"],
        "jeans": ["Jeans"],
        "skirt": ["Skirts"],
        "shorts": ["Shorts"],
    },
    "dress": {
        "dress": ["Dresses", "Jumpsuit"],
    },
    "dupatta": {
        "dupatta": ["Dupatta", "Shawl"],
        "scarf": ["Scarves", "Stoles"],
    },
    "footwear": {
        "heels": ["Heels"],
        "flats/sandals": ["Flats", "Sandals", "Sports Sandals"],
        "shoes": ["Casual Shoes", "Formal Shoes", "Sports Shoes"],
        "flip flops": ["Flip Flops"],
    },
}

# Which style each type signals (types not listed are neutral).
TYPE_STYLE = {
    "kurta": "Eastern", "tunic": "Eastern", "shalwar": "Eastern",
    "churidar/leggings": "Eastern", "dupatta": "Eastern",
    "top": "Western", "shirt": "Western", "t-shirt": "Western", "jacket": "Western",
    "jeans": "Western", "skirt": "Western", "shorts": "Western", "dress": "Western",
    "scarf": "Western",
}


def outfit_style(types):
    """Eastern / Western / Fusion from the predicted garment types (None if unknown)."""
    styles = {TYPE_STYLE[t] for t in types if t in TYPE_STYLE}
    if styles == {"Eastern"}:
        return "Eastern"
    if styles == {"Western"}:
        return "Western"
    if styles:
        return "Fusion"
    return None


TYPES = [t for group in TYPE_GROUPS.values() for t in group]
ARTICLE_TO_TYPE = {a: t for group in TYPE_GROUPS.values() for t, arts in group.items()
                   for a in arts}
GARMENT_TYPES = {g: [TYPES.index(t) for t in group] for g, group in TYPE_GROUPS.items()}

PATTERNS = ["solid", "printed", "striped", "checked", "embroidered"]
_PATTERN_WORDS = [  # checked in this order: the first match wins
    ("embroidered", r"\bembroider(ed|y)\b"),
    ("striped", r"\bstripe[sd]?\b"),
    ("checked", r"\bcheck(ed|s)?\b|\bplaid\b"),
    ("printed", r"\bprint(ed|s)?\b|\bfloral\b"),
    ("solid", r"\bsolid\b|\bplain\b"),
]

INPUT_SIZE = (96, 72)            # (height, width): FPI small images are 80x60 portrait
IGNORE = -1


def pattern_from_name(name):
    """Pattern label from a product name, or None if no keyword matches."""
    text = str(name).lower()
    for label, pattern in _PATTERN_WORDS:
        if re.search(pattern, text):
            return label
    return None


def read_styles(styles_csv, image_dir):
    """Rows of Fashion Product Images styles.csv that map to one of our types and
    whose image exists: [(path, type index, pattern index or IGNORE)]."""
    image_dir = Path(image_dir)
    items = []
    with open(styles_csv, encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader)
        n = len(header)
        for row in reader:
            if len(row) < n:
                continue
            row = row[:n - 1] + [",".join(row[n - 1:])]   # product names can contain commas
            rec = dict(zip(header, row))
            t = ARTICLE_TO_TYPE.get(rec.get("articleType", "").strip())
            path = image_dir / f"{rec['id']}.jpg"
            if t is None or not path.exists():
                continue
            p = pattern_from_name(rec.get("productDisplayName", ""))
            items.append((str(path), TYPES.index(t), PATTERNS.index(p) if p else IGNORE))
    return items


def split_items(items, ratios=(0.8, 0.1, 0.1), seed=42):
    idx = np.random.default_rng(seed).permutation(len(items))
    a = int(ratios[0] * len(items))
    b = a + int(ratios[1] * len(items))
    return ([items[i] for i in idx[:a]], [items[i] for i in idx[a:b]],
            [items[i] for i in idx[b:]])


# ---------------------------------------------------------------------------
# CNN
# ---------------------------------------------------------------------------

def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class GarmentCNN(nn.Module):
    """Small CNN, trained from scratch, with a type head and a pattern head.
    `features` ends at the last conv layer, which Grad-CAM uses."""

    def __init__(self, n_types=len(TYPES), n_patterns=len(PATTERNS), base=32, dropout=0.3):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.features = nn.Sequential(conv_block(3, c[0]), conv_block(c[0], c[1]),
                                      conv_block(c[1], c[2]), conv_block(c[2], c[3]))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.type_head = nn.Linear(c[3], n_types)
        self.pattern_head = nn.Linear(c[3], n_patterns)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        f = self.drop(self.pool(self.features(x)).flatten(1))
        return self.type_head(f), self.pattern_head(f)


MEAN = np.array([0.5, 0.5, 0.5], np.float32)
STD = np.array([0.25, 0.25, 0.25], np.float32)


def prepare(bgr, size=INPUT_SIZE):
    """Resize (keeping aspect, white padding like product photos) and normalise."""
    th, tw = size
    h, w = bgr.shape[:2]
    s = min(th / h, tw / w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    top, left = (th - nh) // 2, (tw - nw) // 2
    img = cv2.copyMakeBorder(img, top, th - nh - top, left, tw - nw - left,
                             cv2.BORDER_CONSTANT, value=(255, 255, 255))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


class GarmentDataset(Dataset):
    def __init__(self, items, train=False, size=INPUT_SIZE):
        self.items, self.train, self.size = items, train, size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, t, p = self.items[i]
        img = cv2.imread(path)
        if img is None:
            img = np.full((80, 60, 3), 255, np.uint8)
        if self.train:
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
            if rng.random() < 0.5:
                img = img[:, ::-1]
            hsv = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] *= rng.uniform(0.8, 1.2)
            hsv[..., 2] *= rng.uniform(0.8, 1.2)
            img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        return prepare(img, self.size), t, p


def load_cnn(path, device="cpu"):
    """Load a trained GarmentCNN, or return None (with a warning) if the checkpoint was
    trained on a different type list and must be retrained."""
    ckpt = torch.load(path, map_location=device)
    if ckpt.get("types", TYPES) != TYPES or ckpt.get("patterns", PATTERNS) != PATTERNS:
        print(f"Warning: {path} was trained on other garment types; retrain it with "
              "`python -m src.train_classifier`. Type/pattern labels are switched off.")
        return None
    model = GarmentCNN(base=ckpt.get("base", 32))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


EASTERN_PRIOR = 3.0   # how much more likely eastern types are when a dupatta is in the photo


@torch.no_grad()
def predict(model, crop_bgr, garment=None, eastern_context=False):
    """Type and pattern for one garment crop. If `garment` is given, only that garment's
    types are considered (an upper-garment crop cannot be called 'heels').

    The crop and its mirror image are both classified and averaged. With
    `eastern_context` (the segmentation found a dupatta), eastern types (kurta, shalwar...)
    get a prior weight of EASTERN_PRIOR: a crop alone cannot tell a long kameez from a
    shirt, but the rest of the outfit can."""
    device = next(model.parameters()).device
    x = prepare(crop_bgr)[None].to(device)
    t1, p1 = model(x)
    t2, p2 = model(x.flip(-1))
    tp = (t1.softmax(1) + t2.softmax(1))[0] / 2
    pp = (p1.softmax(1) + p2.softmax(1))[0] / 2
    if garment in GARMENT_TYPES:
        allowed = torch.zeros_like(tp)
        allowed[GARMENT_TYPES[garment]] = 1
        tp = tp * allowed
    if eastern_context:
        weight = torch.tensor([EASTERN_PRIOR if TYPE_STYLE.get(t) == "Eastern" else 1.0
                               for t in TYPES], device=tp.device)
        tp = tp * weight
    tp = tp / tp.sum().clamp(min=1e-8)
    return {"type": TYPES[int(tp.argmax())], "type_conf": round(float(tp.max()), 3),
            "pattern": PATTERNS[int(pp.argmax())], "pattern_conf": round(float(pp.max()), 3)}


# ---------------------------------------------------------------------------
# HOG + SVM baseline
# ---------------------------------------------------------------------------

_HOG = cv2.HOGDescriptor((64, 96), (16, 16), (8, 8), (8, 8), 9)


def hog_features(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return _HOG.compute(cv2.resize(gray, (64, 96))).ravel()


def colour_histogram(bgr, bins=8):
    """Small HSV histogram so the classical baseline also sees colour/texture cues."""
    hsv = cv2.cvtColor(cv2.resize(bgr, (64, 96)), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [bins, bins], [0, 180, 0, 256]).ravel()
    return hist / max(hist.sum(), 1)


def classical_features(bgr):
    return np.concatenate([hog_features(bgr), colour_histogram(bgr)])


def train_svm(items, label_index, C=0.5, max_iter=5000):
    """Fit a linear SVM on HOG features. label_index: 1 for type, 2 for pattern."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    X, y = [], []
    for item in items:
        if item[label_index] == IGNORE:
            continue
        img = cv2.imread(item[0])
        if img is None:
            continue
        X.append(classical_features(img))
        y.append(item[label_index])
    clf = make_pipeline(StandardScaler(), LinearSVC(C=C, max_iter=max_iter))
    clf.fit(np.array(X), np.array(y))
    return clf
