"""Approach B, the student: our own U-Net, trained from scratch (random initial weights).

No pretrained backbone: every weight is learned from our outfit photos. Training labels
come from the VLM teacher (src/label_assist.py, Qwen3-VL + SAM), replaced by a
hand-corrected mask wherever one exists. The student is small (base width 32) so it runs
fast on a laptop CPU, which the teacher cannot.

Reference: Ronneberger et al., U-Net (MICCAI 2015).
"""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.preprocess import bilateral, clahe_lab

from src.classes import CLASSES  # noqa: E402
INPUT_SIZE = (384, 256)          # (height, width): portrait, divisible by 16


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """(3x3 conv -> BatchNorm -> ReLU) x 2."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Upsample, concatenate the skip connection, then DoubleConv."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:          # odd input sizes
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """4-level U-Net. Output: per-pixel class logits, same height and width as input."""

    def __init__(self, n_classes=len(CLASSES), in_ch=3, base=32, dropout=0.2):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.inc = DoubleConv(in_ch, c[0])
        self.down1, self.down2 = Down(c[0], c[1]), Down(c[1], c[2])
        self.down3, self.down4 = Down(c[2], c[3]), Down(c[3], c[4])
        self.drop = nn.Dropout2d(dropout)
        self.up1, self.up2 = Up(c[4], c[3], c[3]), Up(c[3], c[2], c[2])
        self.up3, self.up4 = Up(c[2], c[1], c[1]), Up(c[1], c[0], c[0])
        self.head = nn.Conv2d(c[0], n_classes, 1)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        # Random (He) initialisation: training starts from scratch.
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.drop(self.down4(x4))
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.head(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

IGNORE = 255                      # mask value for "don't learn from this pixel"
MEAN = np.array([0.5, 0.5, 0.5], np.float32)
STD = np.array([0.25, 0.25, 0.25], np.float32)


def enhance_for_model(bgr):
    """Same filtering as the pipeline's pre-processing (bilateral + CLAHE)."""
    return clahe_lab(bilateral(bgr))


def to_tensor(bgr):
    """BGR uint8 HxWx3 -> normalised float tensor 3xHxW (RGB)."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


def letterbox(image, mask, size=INPUT_SIZE):
    """Resize to fit `size` keeping aspect ratio, pad the rest (mask padded with 0)."""
    th, tw = size
    h, w = image.shape[:2]
    s = min(th / h, tw / w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    img = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    top, left = (th - nh) // 2, (tw - nw) // 2
    img = cv2.copyMakeBorder(img, top, th - nh - top, left, tw - nw - left,
                             cv2.BORDER_CONSTANT, value=(127, 127, 127))
    if mask is not None:
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        mask = cv2.copyMakeBorder(mask, top, th - nh - top, left, tw - nw - left,
                                  cv2.BORDER_CONSTANT, value=0)
    return img, mask, (top, left, nh, nw)


def augment(image, mask, rng, strong=False):
    """Random flip, scale/shift/rotate, and colour jitter. Mask follows geometry only."""
    h, w = image.shape[:2]
    if rng.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]

    angle = rng.uniform(-10, 10)
    scale = rng.uniform(0.8, 1.2)
    tx, ty = rng.uniform(-0.08, 0.08) * w, rng.uniform(-0.08, 0.08) * h
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += (tx, ty)
    image = cv2.warpAffine(np.ascontiguousarray(image), M, (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
    mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (w, h), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # colour jitter in HSV: hue shift kept small so garment colour classes stay plausible
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
    hsv[..., 1] *= rng.uniform(0.75, 1.25)
    hsv[..., 2] *= rng.uniform(0.7, 1.3)
    image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if strong:
        image = strong_noise(image, rng)
    return image, mask


def strong_noise(image, rng):
    """Extra input noise for the Noisy Student (Xie et al., 2020): the student must match
    the teacher's answer on a harder version of the photo. Image only; the mask stays."""
    h, w = image.shape[:2]
    if rng.random() < 0.3:                                   # blur
        k = int(rng.choice([3, 5]))
        image = cv2.GaussianBlur(image, (k, k), 0)
    if rng.random() < 0.15:                                  # grey photo
        image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.3:                                   # sensor noise
        noise = rng.normal(0, rng.uniform(4, 12), image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:                                   # cutout: hide a patch
        ch, cw = int(h * rng.uniform(0.1, 0.25)), int(w * rng.uniform(0.1, 0.25))
        y, x = int(rng.integers(0, h - ch)), int(rng.integers(0, w - cw))
        image = image.copy()
        image[y:y + ch, x:x + cw] = 127
    return image


def ignore_edges(mask, width):
    """Mark a band of `width` px around every class boundary as IGNORE.

    Teacher (Qwen3-VL + SAM) masks are least reliable exactly at garment edges, so the
    student is not taught those pixels (a standard noisy-label trick)."""
    if width <= 0:
        return mask
    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    valid = mask != IGNORE
    m = np.where(valid, mask, 0).astype(np.uint8)
    edge = cv2.dilate(m, k) != cv2.erode(m, k)
    out = mask.copy()
    out[edge & valid] = IGNORE
    return out


class OutfitDataset(Dataset):
    """Outfit photos + PNG index masks listed in a split file (one filename per line).

    mask_dir may be one folder or a list of folders, searched in order: e.g.
    [hand-corrected masks, teacher masks] uses a hand mask where it exists and the VLM
    teacher's mask otherwise.
    """

    def __init__(self, split_file, image_dir, mask_dir, train=False, size=INPUT_SIZE,
                 cache=True, lut=None, edge_ignore=0, strong=False):
        self.lut = lut                  # relabels merged classes (see classes.merge_lut)
        self.edge_ignore = edge_ignore  # px band around class edges not learned (teacher masks)
        self.strong = strong            # Noisy Student input noise
        names = Path(split_file).read_text(encoding="utf-8").split()
        self.image_dir = Path(image_dir)
        dirs = [mask_dir] if isinstance(mask_dir, (str, Path)) else list(mask_dir)
        self.mask_dirs = [Path(d) for d in dirs]
        self.items, self.mask_paths = [], {}
        for n in names:
            for d in self.mask_dirs:
                path = d / f"{Path(n).stem}.png"
                if path.exists():
                    self.items.append(n)
                    self.mask_paths[n] = path
                    break
        missing = len(names) - len(self.items)
        if missing:
            print(f"OutfitDataset: {missing} images in {Path(split_file).name} have no mask, skipped")
        self.train, self.size = train, size
        self.use_cache = cache          # keep decoded images in RAM (small datasets only)
        self.cache = {}

    def __len__(self):
        return len(self.items)

    def _load(self, name):
        if name not in self.cache:
            img = cv2.imread(str(self.image_dir / name))
            mask = cv2.imread(str(self.mask_paths[name]), cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                raise FileNotFoundError(name)
            if self.lut is not None:
                mask = self.lut[mask]
            if mask.shape != img.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
            img = enhance_for_model(img)
            img, mask, _ = letterbox(img, mask, self.size)
            mask = ignore_edges(mask, self.edge_ignore)
            if not self.use_cache:
                return img, mask
            self.cache[name] = (img, mask)
        return self.cache[name]

    def __getitem__(self, i):
        img, mask = self._load(self.items[i])
        if self.train:
            # seed from torch so each DataLoader worker gets different augmentations
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
            img, mask = augment(img, mask, rng, strong=self.strong)
        return to_tensor(img), torch.from_numpy(np.ascontiguousarray(mask)).long()


def class_pixel_counts(dataset, n_classes=len(CLASSES), max_items=400, seed=0):
    """Pixel count per class (used for loss weights), from up to `max_items` samples."""
    counts = np.zeros(n_classes, np.int64)
    idx = np.arange(len(dataset))
    if len(idx) > max_items:
        idx = np.random.default_rng(seed).choice(idx, max_items, replace=False)
    for i in idx:
        _, mask = dataset[int(i)]
        counts += np.bincount(mask.numpy().ravel(), minlength=n_classes)[:n_classes]
    return counts


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def dice_loss(logits, target, n_classes=len(CLASSES), eps=1.0):
    """Soft Dice loss averaged over the garment classes (background excluded),
    which helps small classes such as dupatta and footwear."""
    probs = logits.softmax(dim=1)
    valid = (target != IGNORE).unsqueeze(1).float()
    onehot = F.one_hot(target.clamp(max=n_classes - 1) * (target != IGNORE),
                       n_classes).permute(0, 3, 1, 2).float() * valid
    probs = probs * valid
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    union = probs.sum(dims) + onehot.sum(dims)
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice[1:].mean()


class SegLoss(nn.Module):
    """Weighted cross-entropy + Dice."""

    def __init__(self, class_weights=None, dice_weight=1.0, lovasz_weight=0.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE)
        self.dice_weight = dice_weight
        self.lovasz_weight = lovasz_weight

    def forward(self, logits, target):
        loss = self.ce(logits, target)
        if self.dice_weight:
            loss = loss + self.dice_weight * dice_loss(logits, target)
        if self.lovasz_weight:
            loss = loss + self.lovasz_weight * lovasz_softmax(logits.softmax(1), target)
        return loss


def _lovasz_grad(gt_sorted):
    """Gradient of the Lovász extension of the Jaccard loss (Berman et al., CVPR 2018)."""
    gts = gt_sorted.sum()
    inter = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jac = 1.0 - inter / union
    if len(gt_sorted) > 1:
        jac[1:] = jac[1:] - jac[:-1]
    return jac


def lovasz_softmax(probs, target, ignore=IGNORE):
    """Lovász-softmax loss: a smooth surrogate that optimises mean IoU directly, instead of
    per-pixel accuracy, which especially helps thin classes (dupatta, footwear).
    Averaged over the classes present in the batch."""
    c = probs.shape[1]
    probs = probs.permute(0, 2, 3, 1).reshape(-1, c)
    target = target.reshape(-1)
    keep = target != ignore
    probs, target = probs[keep], target[keep]
    if target.numel() == 0:
        return probs.sum() * 0
    losses = []
    for k in range(c):
        fg = (target == k).float()
        if fg.sum() == 0:
            continue
        errors = (fg - probs[:, k]).abs()
        errors_sorted, perm = torch.sort(errors, descending=True)
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg[perm])))
    return torch.stack(losses).mean() if losses else probs.sum() * 0


def class_weights_from_counts(counts):
    """Inverse square-root frequency, normalised to mean 1 over the classes present.
    A class with no pixels (e.g. merged away) gets weight 0 so it does not skew the rest."""
    counts = np.asarray(counts)
    freq = counts / max(counts.sum(), 1)
    w = 1.0 / np.sqrt(np.maximum(freq, 1e-6))
    present = counts > 0
    if present.any() and not present.all():
        w = np.where(present, w, 0.0)
        return torch.tensor(w / w[present].mean(), dtype=torch.float32)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = UNet(n_classes=len(ckpt.get("classes", CLASSES)), base=ckpt.get("base", 32))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def guided_filter(guide, src, radius=8, eps=1e-3):
    """Edge-preserving smoothing of `src` (HxW float) steered by `guide` (HxW float in 0..1),
    He et al. 2013. Used to snap class-probability edges onto real edges in the photo."""
    box = lambda x: cv2.boxFilter(x, -1, (2 * radius + 1, 2 * radius + 1))
    mean_i, mean_p = box(guide), box(src)
    cov_ip = box(guide * src) - mean_i * mean_p
    var_i = box(guide * guide) - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return box(a) * guide + box(b)


@torch.no_grad()
def predict_probs(image, model, size=INPUT_SIZE, enhance=True, flip=True, scales=(1.0,)):
    """Class probabilities (C x H x W, numpy float32) for a BGR image.

    flip: also run the mirrored photo and average (our classes have no left/right).
    scales: run the network at several input sizes and average; a U-Net is fully
    convolutional, so larger inputs give it more pixels per garment (sizes are rounded to
    multiples of 16)."""
    h, w = image.shape[:2]
    img = enhance_for_model(image) if enhance else image
    models = model if isinstance(model, (list, tuple)) else [model]
    device = next(models[0].parameters()).device
    total = None
    for s, model in [(s, m) for m in models for s in scales]:
        sz = (int(round(size[0] * s / 16)) * 16, int(round(size[1] * s / 16)) * 16)
        boxed, _, (top, left, nh, nw) = letterbox(img, None, sz)
        x = to_tensor(boxed)[None].to(device)
        probs = model(x).softmax(1)
        if flip:
            probs = probs + model(x.flip(-1)).softmax(1).flip(-1)
        probs = probs[:, :, top:top + nh, left:left + nw]
        probs = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False)[0]
        total = probs if total is None else total + probs
    total = total / total.sum(0, keepdim=True)
    return total.cpu().numpy().astype(np.float32)


def refine_edges(image, probs, radius=None, eps=1e-3):
    """Snap each class's probability map to the photo's edges with a guided filter."""
    h, w = image.shape[:2]
    radius = radius or max(2, round(min(h, w) / 120))
    guide = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return np.stack([guided_filter(guide, p, radius, eps) for p in probs])


def route_probs(probs_list, dupatta=4, min_share=0.03):
    """Two of our models: [Pakistani-tuned, western-only]. If the Pakistani-tuned model sees
    a real dupatta (at least `min_share` of the garment pixels), the photo is treated as an
    eastern outfit and its answer is used; otherwise the western model's answer."""
    pk, west = probs_list
    pred = pk.argmax(0)
    garments = max(int((pred > 0).sum()), 1)
    return pk if (pred == dupatta).sum() / garments >= min_share else west


@torch.no_grad()
def segment(image, model, size=INPUT_SIZE, enhance=True, flip=True, scales=(1.0,),
            refine=False, combine="average", class_weights=None):
    """Run the U-Net on a BGR image. Returns a uint8 index mask of the image size.

    Pass enhance=False if the image already went through bilateral + CLAHE
    (src.preprocess), so it is not filtered twice. flip/scales: test-time averaging (see
    predict_probs); refine: snap mask edges to the photo's edges (guided filter).
    """
    if isinstance(model, (list, tuple)) and len(model) == 2 and combine == "route":
        probs = route_probs([predict_probs(image, m, size, enhance, flip, scales) for m in model])
    else:
        probs = predict_probs(image, model, size, enhance, flip, scales)
    if refine:
        probs = refine_edges(image, probs)
    if class_weights is not None:          # per-class weights tuned on validation photos
        probs = probs * np.asarray(class_weights, np.float32)[:, None, None]
    return probs.argmax(0).astype(np.uint8)
