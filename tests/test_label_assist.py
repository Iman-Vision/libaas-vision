import json

import numpy as np

from src.config import load_config
from src.label_assist import (CocoWriter, masks_to_index, mask_to_polygons,
                              normalise_label, parse_boxes)

CLASSES = ["background", "upper", "lower", "dress", "dupatta", "footwear"]


def test_config_resolves_placeholders():
    cfg = load_config()
    assert cfg["classes"] == CLASSES
    assert "${" not in cfg["models"]["sam_checkpoint"]
    assert cfg["paths"]["raw_images"].startswith(cfg["paths"]["drive_root"])


def test_normalise_label():
    assert normalise_label("Kurta") == "upper"
    assert normalise_label("printed dupatta") == "dupatta"
    assert normalise_label("pair of khussa shoes") == "footwear"
    assert normalise_label("handbag") is None


def test_parse_boxes_scales_and_filters():
    text = """```json
    [{"label": "kurta", "bbox_2d": [100, 100, 600, 500]},
     {"label": "handbag", "bbox_2d": [0, 0, 10, 10]},
     {"label": "shoes", "bbox_2d": [400, 950, 600, 1200]},
     {"label": "dupatta", "bbox_2d": [5, 5, 5, 5]}]
    ```"""
    boxes = parse_boxes(text, width=200, height=400)
    assert boxes[0] == ("upper", [20, 40, 120, 200])
    assert boxes[1][0] == "footwear" and boxes[1][1][3] == 399  # clipped to image
    assert len(boxes) == 2  # handbag dropped, zero-size dupatta dropped


def test_parse_boxes_bad_text():
    assert parse_boxes("no garments here", 100, 100) == []
    assert parse_boxes("[not json]", 100, 100) == []


def test_masks_to_index_dupatta_over_kameez():
    kameez = np.zeros((10, 10), bool); kameez[2:8, 2:8] = True
    dupatta = np.zeros((10, 10), bool); dupatta[4:6, :] = True
    index = masks_to_index({"upper": kameez, "dupatta": dupatta}, (10, 10), CLASSES)
    assert index[3, 3] == 1
    assert index[5, 5] == 4
    assert index[0, 0] == 0


def test_coco_writer(tmp_path):
    mask = np.zeros((50, 50), bool); mask[10:40, 15:35] = True
    assert mask_to_polygons(mask)
    coco = CocoWriter(CLASSES)
    coco.add("a.jpg", 50, 50, {"lower": mask})
    coco.save(tmp_path / "c.json")
    data = json.loads((tmp_path / "c.json").read_text())
    assert [c["name"] for c in data["categories"]] == CLASSES[1:]
    ann = data["annotations"][0]
    assert ann["category_id"] == 2 and ann["bbox"] == [15.0, 10.0, 20.0, 30.0]


def test_local_config_overrides_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("LIBAAS_IGNORE_LOCAL_CONFIG", raising=False)
    local = tmp_path / "local.yaml"
    local.write_text("paths:\n  drive_root: D:/data\n")
    cfg = load_config(local=local)
    assert cfg["paths"]["drive_root"] == "D:/data"
    assert cfg["paths"]["raw_images"] == "D:/data/data/raw"        # placeholders follow
    assert cfg["classes"][0] == "background"                         # untouched keys kept
    assert load_config(local=tmp_path / "missing.yaml")["paths"]["drive_root"].startswith("/content")
