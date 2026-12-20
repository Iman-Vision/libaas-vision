"""Teacher logic with stand-in models (the real Qwen3-VL + SAM need a GPU)."""

import numpy as np
import pytest

from src import seg_vlm_sam as tv

CLASSES = ["background", "upper", "lower", "dress", "dupatta", "footwear"]


class FakeBoxer:
    def boxes(self, rgb):
        return [("upper", [10, 5, 50, 60]), ("dupatta", [10, 10, 50, 25])]


class FakeSegmenter:
    def masks(self, rgb, boxes):
        out = {}
        for g, (x1, y1, x2, y2) in boxes:
            m = np.zeros(rgb.shape[:2], bool); m[y1:y2, x1:x2] = True
            out[g] = m
        return out


class FakeTeacher:
    boxer, segmenter = FakeBoxer(), FakeSegmenter()


def test_teacher_segment_resolves_overlap():
    idx, boxes = tv.segment(np.zeros((80, 60, 3), np.uint8), FakeTeacher(), CLASSES)
    assert idx[40, 30] == 1 and idx[15, 30] == 4 and idx[70, 30] == 0
    assert len(boxes) == 2


def test_teacher_refuses_cpu():
    t = tv.Teacher("x", "y", device="cpu")
    with pytest.raises(RuntimeError, match="GPU"):
        t.boxer


def test_pipeline_approach_c_with_fake_teacher():
    from src.config import load_config
    from src.pipeline import Models, run_pipeline
    from tests.test_seg_classical import synthetic_outfit
    models = Models(load_config())
    models._teacher = FakeTeacher()
    res = run_pipeline(synthetic_outfit(), "C", models=models, classify=False)
    assert res["record"]["approach"] == "C"
