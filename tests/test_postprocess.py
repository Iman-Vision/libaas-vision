import numpy as np

from src import postprocess as pp


def test_remove_small_blobs():
    m = np.zeros((100, 100), bool)
    m[10:60, 10:60] = True      # 2500 px
    m[80:85, 80:85] = True      # 25 px speck
    out = pp.remove_small_blobs(m, min_area=100)
    assert out[30, 30] and not out[82, 82]


def test_fill_holes_but_not_open_gaps():
    m = np.zeros((60, 60), bool)
    m[10:50, 10:50] = True
    m[25:30, 25:30] = False     # enclosed hole
    m[0:60, 0:3] = True         # touches border: must stay as is
    out = pp.fill_holes(m)
    assert out[27, 27] and not out[5, 30]


def test_clean_index_mask_respects_other_classes():
    idx = np.zeros((80, 80), np.uint8)
    idx[10:70, 10:70] = 1        # kameez
    idx[30:40, 30:40] = 3        # dupatta inside kameez: not a hole to fill
    idx[45:48, 45:48] = 0        # real hole in kameez
    idx[2:4, 75:78] = 4          # tiny footwear speck
    out = pp.clean_index_mask(idx, n_classes=5, min_area=50)
    assert out[35, 35] == 3      # dupatta kept
    assert out[46, 46] == 1      # hole filled
    assert out[3, 76] == 0       # speck removed
