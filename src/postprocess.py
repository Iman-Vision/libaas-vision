"""Post-processing of garment masks: remove small blobs and fill holes."""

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
