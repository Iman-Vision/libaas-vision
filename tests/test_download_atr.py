import numpy as np

from src import download_atr as da
from src.classes import CLASSES


def test_label_mapping():
    lut = da.label_lut()
    atr = np.array([[0, 2, 4, 5], [6, 7, 9, 10], [11, 16, 17, 14]], np.uint8)
    ours = da.convert_mask(atr, lut)
    names = [[CLASSES[v] for v in row] for row in ours]
    assert names == [["background", "background", "upper", "lower"],
                     ["lower", "dress", "footwear", "footwear"],
                     ["background", "background", "dupatta", "background"]]


def test_write_splits(tmp_path):
    names = [f"atr_{i:05d}.jpg" for i in range(100)]
    sizes = da.write_splits(names, tmp_path)
    assert sizes == {"train": 80, "val": 10, "test": 10}
    allnames = sum(((tmp_path / f"{s}.txt").read_text().split() for s in sizes), [])
    assert sorted(allnames) == names
