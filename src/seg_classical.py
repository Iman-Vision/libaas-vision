"""Approach A: classical garment segmentation (no learning).

1. GrabCut from the person box separates the person from the background.
2. Canny edges + colour change, searched only inside body-proportion bands, find the
   hem of the upper garment (kameez, shirt) and the ankle line, splitting upper / lower /
   footwear.
3. k-means in LAB over the upper body separates the dupatta (or scarf) from the upper
   garment: the colour cluster that owns the shoulders but not the area just above the hem.

Limitation: rules cannot tell a one-piece dress from a top and skirt of the same colour,
so approach A never predicts the `dress` class.
4. Skin (face, arms, legs) is removed with a YCrCb colour threshold, since GrabCut keeps
   the whole person but only clothing counts as a garment.
5. Morphological opening and closing clean each garment mask.

Entry point: segment(image, box) -> (index mask, info).
"""

import cv2
import numpy as np

from src.classes import CLASSES, PAINT_ORDER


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
# An upper-garment hem (kameez, long shirt) sits between the waist and below the knee; the ankle line near the bottom.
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
    """Split the person mask into upper, lower and footwear by rows.

    Returns ({garment: bool mask}, {"top", "hem", "ankle", "bottom"} row indices).
    """
    rows = np.flatnonzero(fg.any(axis=1))
    empty = {g: np.zeros_like(fg) for g in ("upper", "lower", "footwear")}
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
        "upper": fg & (r >= head_end) & (r < hem),
        "lower": fg & (r >= hem) & (r < ankle),
        "footwear": fg & (r >= ankle),
    }
    return masks, {"top": top, "hem": hem, "ankle": ankle, "bottom": bottom}


def kmeans_lab(image, mask, k=3, max_samples=20000, seed=0):
    """Cluster the LAB colours of the pixels in `mask`.
    Returns (labels for every masked pixel in row-major order, cluster centres)."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    pix = lab[mask.reshape(-1)]
    if len(pix) < k:
        return np.zeros(len(pix), int), pix[:1] if len(pix) else np.zeros((1, 3), np.float32)
    rng = np.random.default_rng(seed)
    sample = pix[rng.choice(len(pix), min(len(pix), max_samples), replace=False)]
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, centres = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    dists = np.linalg.norm(pix[:, None, :] - centres[None], axis=2)
    return dists.argmin(axis=1), centres


def separate_dupatta(image, upper, rows, k=3, band=0.15, min_dist=20.0, min_share=0.25):
    """Split the upper-body mask into (upper, dupatta) by LAB k-means.

    The upper colour is the most common cluster in a band just above the hem; the
    dupatta is the most common cluster in a band at the shoulders, if it differs from
    the upper colour by at least `min_dist` in LAB and covers at least `min_share` of
    the shoulder band. If not, no dupatta is reported (same-colour dupattas are a known
    failure case of this approach).
    """
    empty = np.zeros_like(upper)
    if upper.sum() < 50 or not rows:
        return upper, empty
    labels, centres = kmeans_lab(image, upper, k=k)
    cluster = np.full(upper.shape, -1, int)
    cluster[upper] = labels

    upper_rows = np.flatnonzero(upper.any(axis=1))
    u_top, u_bot = int(upper_rows[0]), int(upper_rows[-1]) + 1
    span = max(1, int(band * (u_bot - u_top)))
    shoulder = cluster[u_top:u_top + span]
    above_hem = cluster[u_bot - span:u_bot]
    shoulder, above_hem = shoulder[shoulder >= 0], above_hem[above_hem >= 0]
    if len(shoulder) == 0 or len(above_hem) == 0:
        return upper, empty

    upper_c = np.bincount(above_hem, minlength=len(centres)).argmax()
    counts = np.bincount(shoulder, minlength=len(centres))
    dupatta_c = counts.argmax()
    if dupatta_c == upper_c:
        return upper, empty
    if np.linalg.norm(centres[dupatta_c] - centres[upper_c]) < min_dist:
        return upper, empty
    if counts[dupatta_c] / len(shoulder) < min_share:
        return upper, empty
    dupatta = cluster == dupatta_c
    return upper & ~dupatta, dupatta


def skin_mask(image, cr=(135, 180), cb=(85, 135), kernel=5):
    """Skin pixels by the classic YCrCb threshold (Chai and Ngan, 1999), smoothed by an
    opening so isolated skin-coloured fabric pixels are not removed."""
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    m = ((ycrcb[..., 1] >= cr[0]) & (ycrcb[..., 1] <= cr[1]) &
         (ycrcb[..., 2] >= cb[0]) & (ycrcb[..., 2] <= cb[1])).astype(np.uint8)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, se).astype(bool)


def clean(mask, kernel=5):
    """Morphological opening (drop specks) then closing (fill small gaps)."""
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, se)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, se)
    return m.astype(bool)




def segment(image, box=None, classes=CLASSES, kernel=5, remove_skin=True, max_skin_share=0.6):
    """Run approach A on a BGR image.

    Returns (index mask uint8 of the image size, info dict with the person mask and
    boundary rows). Pixel values follow `classes` (0 = background).
    """
    fg = grabcut_person(image, box)
    parts, rows = split_body(image, fg)
    upper, dupatta = separate_dupatta(image, parts["upper"], rows)
    parts["upper"], parts["dupatta"] = upper, dupatta
    if remove_skin:
        skin = skin_mask(image)
        for g, m in parts.items():
            # a garment that is mostly "skin-coloured" is probably a beige/peach garment,
            # not skin: keep it whole
            if m.any() and (m & skin).sum() / m.sum() < max_skin_share:
                parts[g] = m & ~skin

    index = np.zeros(image.shape[:2], np.uint8)
    for garment in PAINT_ORDER:
        if garment in parts:                      # approach A never predicts "dress"
            index[clean(parts[garment], kernel)] = classes.index(garment)
    return index, {"person": fg, "rows": rows}
