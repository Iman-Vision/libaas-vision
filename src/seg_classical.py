"""Approach A: classical garment segmentation (no learning).

1. GrabCut from the person box separates the person from the background.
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
