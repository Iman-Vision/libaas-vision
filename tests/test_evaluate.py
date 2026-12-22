import numpy as np
import pytest

from src import evaluate as ev

CLASSES = ["background", "upper", "lower", "dress", "dupatta", "footwear"]


def test_perfect_prediction():
    gt = np.zeros((10, 10), np.uint8); gt[:5] = 1; gt[5:] = 2
    m = ev.seg_metrics(ev.confusion_matrix(gt, gt, 5), CLASSES)
    assert m["pixel_accuracy"] == 1.0 and m["miou"] == 1.0
    assert m["iou"]["dupatta"] is None          # absent class is not counted


def test_known_iou_values():
    gt = np.zeros((1, 10), np.uint8); gt[0, :6] = 1
    pred = np.zeros((1, 10), np.uint8); pred[0, 3:8] = 1
    m = ev.seg_metrics(ev.confusion_matrix(pred, gt, 5), CLASSES)
    # kameez: inter 3 (cols 3-5), union 8 (cols 0-7) ; background: inter 2, union 7
    assert m["iou"]["upper"] == pytest.approx(3 / 8)
    assert m["iou"]["background"] == pytest.approx(2 / 7)
    assert m["miou"] == pytest.approx((3 / 8 + 2 / 7) / 2)
    assert m["miou_garments"] == pytest.approx(3 / 8)
    assert m["pixel_accuracy"] == pytest.approx(0.5)


def test_evaluate_segmentation_on_files(tmp_path):
    import cv2
    from src.config import load_config
    from src.pipeline import Models
    from tests.test_seg_classical import synthetic_outfit, truth_person
    from tests.test_seg_classical import HEM, ANKLE
    img = synthetic_outfit(with_dupatta=False)
    gt = np.zeros(img.shape[:2], np.uint8)
    person = truth_person()
    rows = np.arange(gt.shape[0])[:, None]
    gt[person & (rows < HEM)] = 1
    gt[person & (rows >= HEM) & (rows < ANKLE)] = 2
    gt[person & (rows >= ANKLE)] = 5
    (tmp_path / "img").mkdir(); (tmp_path / "mask").mkdir()
    cv2.imwrite(str(tmp_path / "img" / "o.png"), img)
    cv2.imwrite(str(tmp_path / "mask" / "o.png"), gt)
    cfg = load_config()
    m, rows_out = ev.evaluate_segmentation("A", ["o.png", "missing.png"], tmp_path / "img",
                                           tmp_path / "mask", Models(cfg), cfg)
    assert len(rows_out) == 1
    assert m["pixel_accuracy"] > 0.9 and m["iou"]["lower"] > 0.7


def test_label_metrics():
    m = ev.label_metrics(["kurta", "kurta", "shirt", None], ["kurta", "shirt", "shirt", "kurta"])
    assert m["n"] == 3 and m["accuracy"] == pytest.approx(2 / 3)
    # kurta: tp1 fp0 fn1 -> 2/3 ; shirt: tp1 fp1 fn0 -> 2/3
    assert m["macro_f1"] == pytest.approx(2 / 3)
    assert ev.label_metrics([None], ["x"])["n"] == 0
    assert ev.label_metrics(["kurta"], [None])["accuracy"] == 0


def test_colour_agreement():
    c = ev.colour_agreement(["Maroon", "white", ""], [["Maroon", "Gold"], ["Cream", "White"], ["Red"]])
    assert c == {"top1": 0.5, "topk": 1.0, "n": 2}


def test_evaluate_attributes_colour_only(tmp_path):
    import cv2
    from src.config import load_config
    from src.pipeline import Models
    from tests.test_seg_classical import synthetic_outfit
    cv2.imwrite(str(tmp_path / "o.png"), synthetic_outfit(with_dupatta=False))
    labels = {"o.png": {"upper": {"type": "kurta", "pattern": "solid", "colour": "red"},
                        "lower": {"type": None, "pattern": None, "colour": "white"}}}
    cfg = load_config()
    cfg["models"]["classifier_weights"] = str(tmp_path / "none.pt")   # no classifier
    rows = ev.evaluate_attributes("A", labels, tmp_path, Models(cfg), cfg)
    colour = [r for r in rows if r["task"] == "colour"][0]
    assert colour["accuracy"] == 1.0 and colour["n"] == 2
    typ = [r for r in rows if r["task"] == "type"][0]
    assert typ["n"] == 1 and typ["accuracy"] == 0      # no classifier weights: counted wrong


def test_benchmark_and_merge(tmp_path):
    from src.config import load_config
    from src.pipeline import Models
    from tests.test_seg_classical import synthetic_outfit
    cfg = load_config()
    r = ev.benchmark("A", [synthetic_outfit()] * 3, Models(cfg), cfg, warmup=1)
    assert r["images"] == 3 and r["fps"] > 0 and r["seconds_mean"] > 0
    path = tmp_path / "speed.csv"
    ev.merge_speed_rows(path, [{"approach": "A", "device": "T4", "fps": 1}])
    ev.merge_speed_rows(path, [{"approach": "A", "device": "CPU", "fps": 2}])
    rows = ev.merge_speed_rows(path, [{"approach": "A", "device": "T4", "fps": 3}])
    assert sorted((r["device"], str(r["fps"])) for r in rows) == [("CPU", "2"), ("T4", "3")]
    assert "CPU" in ev.device_name("cpu")


def test_merge_rows_by_approach_keeps_other_methods(tmp_path):
    import csv
    path = tmp_path / "seg.csv"
    ev.merge_rows_by_approach(path, [{"approach": "A", "miou": "0.25"}])
    ev.merge_rows_by_approach(path, [{"approach": "B", "miou": "0.5"}])
    rows = ev.merge_rows_by_approach(path, [{"approach": "A", "miou": "0.3"}])
    assert sorted((r["approach"], r["miou"]) for r in rows) == [("A", "0.3"), ("B", "0.5")]
    with open(path, encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 2
