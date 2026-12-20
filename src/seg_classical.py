"""Approach A: classical garment segmentation (no learning).

1. GrabCut from the person box separates the person from the background.
2. Canny edges + colour change, searched only inside body-proportion bands, find the
   kameez hem and the ankle line, splitting kameez / shalwar / footwear.
"""

import cv2
import numpy as np

CLASSES = ["background", "kameez", "shalwar", "dupatta", "footwear"]


def grabcut_person(image, box=None, iterations=5, inset=0.03):
    """Foreground (person) mask by GrabCut initialised from a box.

    image: BGR uint8. box: (x1, y1, x2, y2); if None or covering the whole image, a
    rectangle inset by `inset` of the image size is used, since GrabCut needs some
    known background outside the rectangle.
    Returns a bool mask of the image size.
    """
    h, w = image.shape[:2]
    if box is None:
        box = (0, 0, w, h)
    x1, y1, x2, y2 = box
    mx, my = round(w * inset), round(h * inset)
    x1, y1 = max(x1, mx), max(y1, my)
    x2, y2 = min(x2, w - mx), min(y2, h - my)
    if x2 - x1 < 10 or y2 - y1 < 10:
        return np.zeros((h, w), bool)

    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(image, mask, (x1, y1, x2 - x1, y2 - y1), bgd, fgd, iterations,
                cv2.GC_INIT_WITH_RECT)
    return np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))


# Body-proportion bands, as fractions of the person's height (top of head = 0, sole = 1).
# A kameez hem sits between mid-thigh and below the knee; the ankle line near the bottom.
HEAD_END = 0.12          # rows above this are head/hair, never garment
HEM_BAND = (0.40, 0.78)
ANKLE_BAND = (0.86, 0.975)
HEM_DEFAULT, ANKLE_DEFAULT = 0.60, 0.94


def _normalise(v):
    v = v - v.min()
    return v / v.max() if v.max() > 0 else v


def row_boundary_score(image, fg, smooth=7):
    """Score each row for being a horizontal garment boundary.

    Combines (a) the share of foreground pixels in the row that are Canny edges and
    (b) the LAB colour change between the foreground rows just above and below.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150) > 0
    width = np.maximum(fg.sum(axis=1), 1)
    edge_score = (edges & fg).sum(axis=1) / width

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    counts = fg.sum(axis=1)
    sums = (lab * fg[..., None]).sum(axis=1)
    row_mean = np.where(counts[:, None] > 0, sums / np.maximum(counts, 1)[:, None], np.nan)
    # fill empty rows from neighbours so differences stay defined
    for c in range(3):
        col = row_mean[:, c]
        good = ~np.isnan(col)
        if good.any():
            row_mean[:, c] = np.interp(np.arange(len(col)), np.flatnonzero(good), col[good])
        else:
            row_mean[:, c] = 0
    k = max(1, smooth)
    above = np.array([row_mean[max(0, i - k):i].mean(axis=0) if i > 0 else row_mean[0]
                      for i in range(len(row_mean))])
    below = np.array([row_mean[i:i + k].mean(axis=0) for i in range(len(row_mean))])
    colour_score = np.linalg.norm(above - below, axis=1)

    kernel = np.ones(smooth) / smooth
    edge_score = np.convolve(edge_score, kernel, mode="same")
    return _normalise(edge_score) + _normalise(colour_score)


def find_boundary(score, top, height, band, default, min_score=0.5):
    """Best-scoring row inside a proportional band of the person's height."""
    lo, hi = top + int(band[0] * height), top + int(band[1] * height)
    lo, hi = max(lo, 0), min(hi, len(score))
    if hi - lo < 2:
        return top + int(default * height)
    best = lo + int(np.argmax(score[lo:hi]))
    if score[best] < min_score:
        return top + int(default * height)
    return best


def split_body(image, fg):
    """Split the person mask into kameez, shalwar and footwear by rows.

    Returns ({garment: bool mask}, {"top", "hem", "ankle", "bottom"} row indices).
    """
    rows = np.flatnonzero(fg.any(axis=1))
    empty = {g: np.zeros_like(fg) for g in ("kameez", "shalwar", "footwear")}
    if len(rows) < 10:
        return empty, {}
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    height = bottom - top

    score = row_boundary_score(image, fg)
    hem = find_boundary(score, top, height, HEM_BAND, HEM_DEFAULT)
    ankle = find_boundary(score, top, height, ANKLE_BAND, ANKLE_DEFAULT)
    ankle = max(ankle, hem + 1)
    head_end = top + int(HEAD_END * height)

    r = np.arange(fg.shape[0])[:, None]
    masks = {
        "kameez": fg & (r >= head_end) & (r < hem),
        "shalwar": fg & (r >= hem) & (r < ankle),
        "footwear": fg & (r >= ankle),
    }
    return masks, {"top": top, "hem": hem, "ankle": ankle, "bottom": bottom}
