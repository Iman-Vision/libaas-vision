"""Pre-processing: resize, bilateral filter, CLAHE on the LAB L channel.

All functions take and return BGR uint8 images (OpenCV convention).
"""

import cv2
import numpy as np

DEFAULTS = {
    "max_side": 768,
    "bilateral": {"d": 9, "sigma_color": 75, "sigma_space": 75},
    "clahe": {"clip_limit": 2.0, "tile_grid": 8},
}


def resize_max_side(image, max_side=768):
    """Shrink so the longer side is at most max_side (never upscales).
    Returns (image, scale) where scale = new / old."""
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (round(w * scale), round(h * scale)),
                           interpolation=cv2.INTER_AREA)
    return image, scale


def bilateral(image, d=9, sigma_color=75, sigma_space=75):
    """Edge-preserving smoothing: removes noise and fabric texture, keeps garment edges."""
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def clahe_lab(image, clip_limit=2.0, tile_grid=8):
    """Even out lighting by CLAHE on the L channel only, so colours (a, b) are unchanged."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def enhance(image, cfg=None):
    """Resize, bilateral filter, CLAHE. Returns (image, scale)."""
    cfg = {**DEFAULTS, **(cfg or {})}
    image, scale = resize_max_side(image, cfg["max_side"])
    image = bilateral(image, **cfg["bilateral"])
    image = clahe_lab(image, **cfg["clahe"])
    return image, scale


_HOG = None


def _hog():
    global _HOG
    if _HOG is None:
        _HOG = cv2.HOGDescriptor()
        _HOG.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return _HOG


def detect_person(image, detect_height=400, pad=0.25):
    """Find the main person with OpenCV's HOG + linear SVM people detector.

    Outfit photos often show one person filling the frame, which the 64x128 HOG window
    cannot match, so the image is shrunk and padded with a border before detection.
    Returns (x1, y1, x2, y2) in image pixels for the largest detection, or None.
    """
    h, w = image.shape[:2]
    s = detect_height / h
    small = cv2.resize(image, (max(1, round(w * s)), detect_height))
    b = round(detect_height * pad)
    padded = cv2.copyMakeBorder(small, b, b, b, b, cv2.BORDER_REPLICATE)

    rects, weights = _hog().detectMultiScale(padded, winStride=(8, 8), padding=(8, 8),
                                             scale=1.05)
    if len(rects) == 0:
        return None
    # largest box, weighted by detector confidence
    best = max(range(len(rects)),
               key=lambda i: rects[i][2] * rects[i][3] * float(np.ravel(weights)[i]))
    x, y, bw, bh = rects[best]
    x1, y1 = (x - b) / s, (y - b) / s
    x2, y2 = (x + bw - b) / s, (y + bh - b) / s
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < 0.1 * w or y2 - y1 < 0.2 * h:
        return None
    return x1, y1, x2, y2


def expand_box(box, shape, margin=0.08):
    """Grow a box by a fraction of its size on each side (HOG boxes cut off feet/hands)."""
    h, w = shape[:2]
    x1, y1, x2, y2 = box
    mx, my = round((x2 - x1) * margin), round((y2 - y1) * margin)
    return max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)


def crop_person(image, margin=0.08):
    """Detect the person and crop to them. Falls back to the whole image when no
    person is found. Returns (crop, box, detected)."""
    h, w = image.shape[:2]
    box = detect_person(image)
    detected = box is not None
    box = expand_box(box, image.shape, margin) if detected else (0, 0, w, h)
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2], box, detected


def preprocess(image, cfg=None, crop=True):
    """Full pre-processing stage.

    Returns a dict:
      image     enhanced (resized, filtered, CLAHE) and cropped to the person
      full      enhanced image before cropping
      box       person box (x1, y1, x2, y2) in `full` coordinates
      detected  False if no person was found and the whole image was kept
      scale     resize factor from the original image to `full`
    """
    full, scale = enhance(image, cfg)
    if crop:
        cropped, box, detected = crop_person(full)
    else:
        h, w = full.shape[:2]
        cropped, box, detected = full, (0, 0, w, h), False
    return {"image": cropped, "full": full, "box": box, "detected": detected, "scale": scale}
