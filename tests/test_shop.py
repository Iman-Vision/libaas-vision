import cv2
import numpy as np

from src import shop


def product(colour, shape="rect"):
    img = np.full((80, 60, 3), 255, np.uint8)
    if shape == "rect":
        img[10:70, 10:50] = colour
    else:
        cv2.circle(img, (30, 40), 22, colour, -1)
    return img


def test_colour_signature_ignores_white_background():
    a = shop.colour_signature(product((40, 30, 190)))
    b = shop.colour_signature(product((40, 30, 190), "circle"))
    assert np.minimum(a, b).sum() > 0.95          # same colour, different shape
    c = shop.colour_signature(product((190, 60, 30)))
    assert np.minimum(a, c).sum() < 0.1


def test_search_ranks_same_colour_and_class_first(tmp_path):
    enc = shop.ShapeEncoder()
    items = [("red_top", "upper", (40, 30, 190)), ("blue_top", "upper", (190, 60, 30)),
             ("red_jeans", "lower", (40, 30, 190)), ("green_top", "upper", (40, 160, 40))]
    colours, shapes, meta = [], [], []
    for name, g, col in items:
        img = product(col)
        colours.append(shop.colour_signature(img)); shapes.append(enc(img))
        meta.append((name, g, "top", name, ""))
    index = {"colour": np.stack(colours), "shape": np.stack(shapes),
             "meta": np.array(meta, dtype=object), "encoder": "hog"}
    shop.save_index(index, tmp_path / "i.npz")
    index = shop.load_index(tmp_path / "i.npz")
    res = shop.search(index, product((45, 35, 185)), enc, garment="upper", k=3)
    assert [r[3] for r in res][0] == "red_top"
    assert all(r[3] != "red_jeans" for r in res)
