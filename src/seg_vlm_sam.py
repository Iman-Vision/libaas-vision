"""Teacher: zero-shot garment segmentation with Qwen3-VL + SAM (pretrained, not ours).

Qwen3-VL is asked for one box per garment and SAM turns each box into a mask. In this
project the teacher has two jobs:

1. Label the outfit photos so our own U-Net (the student, src/seg_unet.py) can be
   trained from scratch on them (src/label_assist.py writes those labels).
2. Act as a reference in the evaluation: how close does our small, fast student get to
   the large, slow teacher?

The models need a GPU (Colab T4); on a CPU-only laptop they are too large to run.
"""

from src.label_assist import BoxSegmenter, GarmentBoxer
from src.postprocess import resolve_overlaps


class Teacher:
    """Holds the two pretrained models; loads them on first use."""

    def __init__(self, vlm_name, sam_checkpoint, sam_type="vit_b", device=None):
        self.vlm_name, self.sam_checkpoint, self.sam_type = vlm_name, sam_checkpoint, sam_type
        self.device = device
        self._boxer = self._segmenter = None

    def _check_device(self):
        import torch
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device != "cuda":
            raise RuntimeError(
                "The VLM teacher (Qwen3-VL + SAM) needs a GPU. Run it on Colab with a T4, "
                "or choose the classical baseline or our U-Net student.")

    @property
    def boxer(self):
        if self._boxer is None:
            self._check_device()
            self._boxer = GarmentBoxer(self.vlm_name, device=self.device)
        return self._boxer

    @property
    def segmenter(self):
        if self._segmenter is None:
            self._check_device()
            self._segmenter = BoxSegmenter(self.sam_checkpoint, self.sam_type, device=self.device)
        return self._segmenter


def segment(image_bgr, teacher, classes):
    """Index mask (uint8, image size) from the teacher. Returns (index, boxes)."""
    import cv2

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    boxes = teacher.boxer.boxes(rgb)
    masks = teacher.segmenter.masks(rgb, boxes) if boxes else {}
    if not masks:
        import numpy as np
        return np.zeros(image_bgr.shape[:2], np.uint8), boxes
    return resolve_overlaps(masks, classes, shape=image_bgr.shape), boxes
