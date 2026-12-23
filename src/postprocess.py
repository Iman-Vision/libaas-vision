"""Post-processing of garment masks.

1. Remove small blobs and fill holes, per class.
1b. Drop garment pieces lying away from the person(s), e.g. flowers or a background
    curtain the model mistook for fabric.
2. Resolve overlaps between per-garment masks (approaches that predict each garment
   separately can claim the same pixel twice).
3. Smooth jagged edges by a blurred per-class vote.

Entry point: postprocess(masks_or_index, classes) -> clean uint8 index mask.
"""

import cv2
import numpy as np


def remove_small_blobs(mask, min_area=500):
    """Drop connected components smaller than min_area pixels."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


def fill_holes(mask):
    """Fill enclosed background regions (holes) inside a mask."""
    m = mask.astype(np.uint8)
    h, w = m.shape
    padded = np.pad(m, 1)                       # guarantees the corner is background
    flood = padded.copy()
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    holes = flood[1:-1, 1:-1] == 0
    return mask.astype(bool) | holes


def clean_index_mask(index, n_classes, min_area=500):
    """Per garment class: remove small blobs, then fill holes.

    Removed pixels become background; filled holes only take background pixels, so a
    hole that is really another garment (e.g. a dupatta over the kameez) is kept.
    """
    out = index.copy()
    for c in range(1, n_classes):
        m = index == c
        if not m.any():
            continue
        kept = remove_small_blobs(m, min_area)
        out[m & ~kept] = 0
        filled = fill_holes(kept)
        out[filled & (out == 0)] = c
    return out


def keep_person_regions(index, gap=15, min_share=0.25):
    """Keep only garment pixels belonging to a person-sized region.

    All garment pixels are joined (dilated by `gap` pixels so a dupatta that touches the
    kameez counts as one person); regions smaller than `min_share` of the largest are
    dropped. Several people in one photo are kept when each is large enough."""
    fg = (index > 0).astype(np.uint8)
    if not fg.any():
        return index
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(fg, k), connectivity=8)
    if n <= 2:
        return index
    # size of each region measured on the real garment pixels, not the dilated ones
    sizes = np.bincount(labels[fg.astype(bool)], minlength=n)
    keep = sizes >= min_share * sizes[1:].max()
    keep[0] = False
    out = index.copy()
    out[~keep[labels]] = 0
    return out


def merge_fragments(index, classes, max_share=0.08, mergeable=("upper", "lower", "dress")):
    """Relabel small garment fragments that sit inside another garment.

    A patch of "dress" inside a skirt, or of "lower" inside a long kameez, is almost always
    a model mistake: if a fragment of upper/lower/dress is smaller than `max_share` of all
    garment pixels and most of its border touches one other garment, it takes that
    garment's label. Dupatta and footwear are never merged (they really are small and lie
    over other garments)."""
    garment_px = int((index > 0).sum())
    if not garment_px:
        return index
    out = index.copy()
    kernel = np.ones((3, 3), np.uint8)
    for name in mergeable:
        if name not in classes:
            continue
        c = classes.index(name)
        n, labels, stats, _ = cv2.connectedComponentsWithStats((out == c).astype(np.uint8), 8)
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] > max_share * garment_px:
                continue
            part = labels == k
            ring = cv2.dilate(part.astype(np.uint8), kernel, iterations=2).astype(bool) & ~part
            around = out[ring]
            around = around[(around > 0) & (around != c)]
            if len(around) < 0.6 * ring.sum():      # mostly background around it: leave it
                continue
            out[part] = np.bincount(around).argmax()
    return out


from src.classes import PAINT_ORDER as PRIORITY  # noqa: E402  later garment wins overlaps


def resolve_overlaps(masks, classes, shape=None, priority=PRIORITY):
    """Combine {garment: bool mask} into one index mask, later priority wins."""
    if shape is None:
        shape = next(iter(masks.values())).shape
    index = np.zeros(shape[:2], np.uint8)
    order = [g for g in priority if g in masks] + [g for g in masks if g not in priority]
    for garment in order:
        index[masks[garment].astype(bool)] = classes.index(garment)
    return index


def smooth_edges(index, n_classes, kernel=5):
    """Smooth class boundaries: blur each class's binary mask and take the per-pixel
    argmax. Removes jagged and one-pixel-wide fringes without leaving gaps or
    overlaps. Classes absent from the mask stay absent."""
    if kernel < 3:
        return index
    k = kernel | 1
    present = np.unique(index)
    votes = np.full((n_classes, *index.shape), -1.0, np.float32)
    for c in present:
        votes[c] = cv2.GaussianBlur((index == c).astype(np.float32), (k, k), 0)
    return votes.argmax(axis=0).astype(np.uint8)


def postprocess(masks, classes, min_area=500, smooth_kernel=5, merge=True):
    """Full post-processing. `masks` is an index mask or a {garment: bool mask} dict."""
    index = resolve_overlaps(masks, classes) if isinstance(masks, dict) else masks
    index = clean_index_mask(index, len(classes), min_area)
    index = keep_person_regions(index)
    if merge:
        index = merge_fragments(index, classes)
    return smooth_edges(index, len(classes), smooth_kernel)
