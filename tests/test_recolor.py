import cv2
import numpy as np
import pytest

from src.attributes import name_colour
from src.recolor import parse_colour, recolor


def test_parse_colour():
    assert parse_colour("#ff0000") == (255, 0, 0)
    assert parse_colour("#0f0") == (0, 255, 0)
    assert parse_colour("rgba(10, 20, 30, 1)") == (10, 20, 30)
    assert parse_colour("navy blue") == (25, 35, 90)
    assert parse_colour((1, 2, 3)) == (1, 2, 3)
    with pytest.raises(ValueError):
        parse_colour("not-a-colour")


def test_recolor_changes_colour_keeps_texture_and_background():
    rng = np.random.default_rng(0)
    img = np.full((80, 60, 3), 200, np.uint8)
    garment = np.zeros((80, 60), bool); garment[10:70, 10:50] = True
    stripes = np.where((np.arange(80) // 4) % 2 == 0, 40, 0)[:, None, None]
    red = np.array([40, 30, 190], np.int16)                       # BGR red with stripes
    img[garment] = np.clip(red + stripes, 0, 255)[np.nonzero(garment)[0], 0]
    img = np.clip(img.astype(int) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)

    out = recolor(img, garment, "Navy Blue", lightness=1.0)
    mean_rgb = out[garment].mean(axis=0)[::-1]
    assert name_colour(np.round(mean_rgb).astype(np.uint8)) == "Navy Blue"
    # stripes (texture) still there: rows alternate in lightness
    L_in = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[10:70, 30, 0].astype(int)
    L_out = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)[10:70, 30, 0].astype(int)
    assert np.corrcoef(L_in, L_out)[0, 1] > 0.9
    # background untouched away from the edge
    assert np.abs(out[2, 2].astype(int) - img[2, 2].astype(int)).max() <= 1


def test_recolor_empty_mask_is_noop():
    img = np.full((10, 10, 3), 100, np.uint8)
    assert (recolor(img, np.zeros((10, 10), bool), "Red") == img).all()
