"""Privacy helpers: blur faces before an image is shown, stored or put in the report."""

import cv2

_FACES = None


def blur_faces(image_bgr):
    """Blur detected faces (OpenCV Haar cascade) before anything else sees the image."""
    global _FACES
    if _FACES is None:
        _FACES = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    out = image_bgr.copy()
    min_side = max(24, min(gray.shape) // 20)
    for (x, y, w, h) in _FACES.detectMultiScale(gray, 1.1, 5, minSize=(min_side, min_side)):
        pad = int(0.15 * w)
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(out.shape[1], x + w + pad), min(out.shape[0], y + h + pad)
        k = max(15, (w // 2) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), 0)
    return out
