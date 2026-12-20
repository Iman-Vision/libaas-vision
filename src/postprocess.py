"""Post-processing of garment masks.

1. Remove small blobs and fill holes, per class.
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


# Where two garments claim one pixel, the later one wins: a dupatta drapes over the
# kameez, and shoes sit over the shalwar hem.
PRIORITY = ["kameez", "shalwar", "dupatta", "footwear"]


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


def postprocess(masks, classes, min_area=500, smooth_kernel=5):
    """Full post-processing. `masks` is an index mask or a {garment: bool mask} dict."""
    index = resolve_overlaps(masks, classes) if isinstance(masks, dict) else masks
    index = clean_index_mask(index, len(classes), min_area)
    return smooth_edges(index, len(classes), smooth_kernel)
