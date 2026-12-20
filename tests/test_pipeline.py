"""Smoke test: the whole pipeline runs on 5 images for approaches A and B.

Real outfit photos live on Drive, so this uses 5 synthetic outfits with different
colours and layouts. Approach B uses an untrained (random-weight) U-Net here; the test
checks that every stage runs and returns well-formed output, not accuracy.
"""

import copy
import json

import numpy as np
import pytest

from src.config import load_config
from src.pipeline import Models, run_pipeline

GARMENTS = {"upper", "lower", "dress", "dupatta", "footwear"}


def outfit(seed):
    rng = np.random.default_rng(seed)
    h, w = 480, 300
    img = np.full((h, w, 3), rng.integers(120, 200), np.uint8)
    x1, x2 = 90 + seed * 4, 210 - seed * 4
    top, hem, ankle, bottom = 40, 250 + seed * 8, 430, 460
    kameez, shalwar, shoes, dupatta = (rng.integers(0, 256, 3) for _ in range(4))
    img[top:hem, x1:x2] = kameez
    if seed % 2 == 0:
        img[top + 50:top + 110, x1:x2] = dupatta
    img[hem:ankle, x1 + 15:x2 - 15] = shalwar
    img[ankle:bottom, x1 + 10:x2 - 10] = shoes
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


IMAGES = [outfit(s) for s in range(5)]


def check_result(res, approach, classes):
    idx = res["index"]
    assert idx.dtype == np.uint8 and idx.shape == res["image"].shape[:2]
    assert idx.max() < len(classes)
    assert res["overlay"].shape == res["image"].shape
    rec = json.loads(json.dumps(res["record"]))     # JSON-serialisable
    assert rec["approach"] == approach and rec["seconds"] > 0
    for g in rec["garments"]:
        assert g["garment"] in GARMENTS
        assert set(res["crops"]) >= {g["garment"]}


@pytest.mark.parametrize("i", range(5))
def test_approach_a(i):
    cfg = load_config()
    res = run_pipeline(IMAGES[i], "A", models=Models(cfg), image_id=f"synthetic_{i}")
    check_result(res, "A", cfg["classes"])
    names = {g["garment"] for g in res["record"]["garments"]}
    assert {"upper", "lower"} <= names           # classical split finds both halves


@pytest.fixture(scope="module")
def models_b(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from src.garment_classifier import GarmentCNN
    from src.seg_unet import CLASSES, UNet
    d = tmp_path_factory.mktemp("weights")
    torch.manual_seed(0)
    torch.save({"model": UNet(base=8).state_dict(), "classes": CLASSES, "base": 8}, d / "unet.pt")
    torch.save({"model": GarmentCNN(base=8).state_dict(), "base": 8}, d / "cnn.pt")
    cfg = copy.deepcopy(load_config())
    cfg["models"]["unet_weights"] = str(d / "unet.pt")
    cfg["models"]["classifier_weights"] = str(d / "cnn.pt")
    return Models(cfg, device="cpu")


@pytest.mark.parametrize("i", range(5))
def test_approach_b(i, models_b):
    res = run_pipeline(IMAGES[i], "B", models=models_b, with_gradcam=True)
    check_result(res, "B", models_b.cfg["classes"])
    for g, heat in res["heatmaps"].items():
        assert heat.shape == res["crops"][g].shape


def test_classifier_tags_added_with_weights(models_b):
    res = run_pipeline(IMAGES[0], "A", models=models_b)
    for g in res["record"]["garments"]:
        assert "type" in g and "pattern" in g


def test_unknown_approach():
    with pytest.raises(ValueError):
        run_pipeline(IMAGES[0], "Z")


def test_missing_unet_weights_message(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["models"]["unet_weights"] = str(tmp_path / "none.pt")
    cfg["models"]["classifier_weights"] = str(tmp_path / "none.pt")
    with pytest.raises(FileNotFoundError, match="train_unet"):
        run_pipeline(IMAGES[0], "B", models=Models(cfg, device="cpu"))
