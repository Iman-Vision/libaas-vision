import json

import numpy as np

from src import output as out

CLASSES = ["background", "upper", "lower", "dress", "dupatta", "footwear"]


def _index():
    idx = np.zeros((100, 60), np.uint8)
    idx[10:55, 10:50] = 1
    idx[55:90, 15:45] = 2
    idx[90:98, 12:48] = 5
    return idx


def test_overlay_colours_garments_only():
    img = np.full((100, 60, 3), 128, np.uint8)
    o = out.overlay(img, _index(), CLASSES, outline=False)
    assert (o[2, 2] == 128).all()                 # background untouched
    assert not (o[30, 30] == 128).all()           # kameez tinted
    assert o.shape == img.shape


def test_crops_and_record():
    img = np.full((100, 60, 3), 50, np.uint8)
    idx = _index()
    crops = out.garment_crops(img, idx, CLASSES)
    assert set(crops) == {"upper", "lower", "footwear"}
    crop, box = crops["lower"]
    assert crop.shape[:2] == (box[3] - box[1], box[2] - box[0])
    assert (crop[0, 0] == 255).all()              # padding outside mask whitened

    rec = out.outfit_record(idx, CLASSES, colours={"upper": [{"name": "Red", "share": 1.0}]},
                            tags={"upper": {"type": "kurta", "type_conf": 0.9}},
                            approach="A", image_id="x.jpg", seconds=0.1234)
    data = json.loads(out.to_json(rec))
    k = data["garments"][0]
    assert k["garment"] == "upper" and k["type"] == "kurta" and k["colours"][0]["name"] == "Red"
    assert k["box"] == [10, 10, 50, 55] and data["seconds"] == 0.123
    assert out.legend(CLASSES).shape[0] == 5 * 28


def test_catalogue_entry():
    rec = {"style": "Eastern", "garments": [
        {"garment": "upper", "label": "kameez", "type": "kurta", "pattern": "printed",
         "colours": [{"name": "Maroon"}, {"name": "Gold"}]},
        {"garment": "lower", "label": "shalwar", "colours": [{"name": "Cream"}]},
        {"garment": "footwear", "label": "footwear", "colours": [{"name": "Brown"}]}]}
    text = out.catalogue_entry(rec)
    assert text == ("Eastern outfit, 2-piece: Maroon kameez (kurta, printed); Cream shalwar; "
                    "Brown footwear. Colours: Maroon, Gold, Cream, Brown.")
    assert out.catalogue_entry({"garments": []}) == "No garments found."
