import numpy as np

from src.export_masks import (coco_to_index_masks, colour_mask_to_index, read_labelmap,
                              rle_string_to_counts, rle_to_mask)
from src.label_assist import CocoWriter

CLASSES = ["background", "upper", "lower", "dress", "dupatta", "footwear"]


def test_round_trip_through_coco_polygons():
    kameez = np.zeros((60, 40), bool); kameez[5:30, 5:35] = True
    shalwar = np.zeros((60, 40), bool); shalwar[30:55, 10:30] = True
    writer = CocoWriter(CLASSES)
    writer.add("img1.jpg", 40, 60, {"upper": kameez, "lower": shalwar})
    coco = {"images": writer.images, "annotations": writer.annotations,
            "categories": writer.categories}

    (name, index), = list(coco_to_index_masks(coco, CLASSES))
    assert name == "img1.jpg"
    assert index.shape == (60, 40)
    assert index[15, 20] == 1 and index[40, 20] == 2 and index[0, 0] == 0
    iou = ((index == 1) & kameez).sum() / ((index == 1) | kameez).sum()
    assert iou > 0.9


def test_uncompressed_rle():
    # 3x2 image, column-major: 1 zero, 3 ones, 2 zeros
    mask = rle_to_mask({"counts": [1, 3, 2]}, height=3, width=2)
    assert mask.tolist() == [[False, True], [True, False], [True, False]]


def test_compressed_rle_matches_known_value():
    # pycocotools encodes [1, 3, 2, 5] as "1322" (4th count stored as delta from 2nd)
    assert rle_string_to_counts("1322") == [1, 3, 2, 5]


def test_cvat_colour_masks(tmp_path):
    (tmp_path / "labelmap.txt").write_text(
        "# label:color_rgb:parts:actions\nbackground:0,0,0::\nKameez:250,50,83::\nshoes:0,0,255::\n")
    colours = read_labelmap(tmp_path / "labelmap.txt")
    bgr = np.zeros((4, 4, 3), np.uint8)
    bgr[0, 0] = (83, 50, 250)  # kameez in BGR
    bgr[3, 3] = (255, 0, 0)    # shoes in BGR
    index = colour_mask_to_index(bgr, colours, CLASSES)
    assert index[0, 0] == 1 and index[3, 3] == 5 and index[1, 1] == 0
