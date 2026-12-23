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
    idx[30:40, 30:40] = 4        # dupatta inside kameez: not a hole to fill
    idx[45:48, 45:48] = 0        # real hole in kameez
    idx[2:4, 75:78] = 5          # tiny footwear speck
    out = pp.clean_index_mask(idx, n_classes=6, min_area=50)
    assert out[35, 35] == 4      # dupatta kept
    assert out[46, 46] == 1      # hole filled
    assert out[3, 76] == 0       # speck removed


CLASSES = ["background", "upper", "lower", "dress", "dupatta", "footwear"]


def test_resolve_overlaps_priority():
    kameez = np.zeros((20, 20), bool); kameez[:12] = True
    dupatta = np.zeros((20, 20), bool); dupatta[5:8] = True
    shalwar = np.zeros((20, 20), bool); shalwar[10:] = True
    idx = pp.resolve_overlaps({"dupatta": dupatta, "upper": kameez, "lower": shalwar}, CLASSES)
    assert idx[6, 0] == 4 and idx[2, 0] == 1 and idx[11, 0] == 2 and idx[15, 0] == 2


def test_smooth_edges_removes_jaggies_keeps_regions():
    idx = np.zeros((60, 60), np.uint8)
    idx[10:50, 10:50] = 1
    idx[10:50:2, 50] = 1          # one-pixel comb on the right edge
    out = pp.smooth_edges(idx, 5, kernel=5)
    assert out[30, 30] == 1 and out[5, 5] == 0
    assert (out[10:50, 50] == 1).sum() < (idx[10:50, 50] == 1).sum()
    assert set(np.unique(out)) <= {0, 1}


def test_postprocess_from_dict():
    k = np.zeros((100, 100), bool); k[10:60, 20:80] = True
    k[30:33, 40:43] = False                     # hole
    s = np.zeros((100, 100), bool); s[55:95, 30:70] = True
    speck = np.zeros((100, 100), bool); speck[2:4, 2:4] = True
    out = pp.postprocess({"upper": k, "lower": s, "footwear": speck}, CLASSES, min_area=50)
    assert out[31, 41] == 1 and out[57, 50] == 2 and out[3, 3] == 0


def test_keep_person_regions_drops_far_blob_keeps_second_person():
    from src.postprocess import keep_person_regions
    idx = np.zeros((200, 300), np.uint8)
    idx[20:180, 20:80] = 1          # person 1
    idx[20:170, 200:255] = 1        # person 2 (similar size): kept
    idx[10:20, 140:150] = 1         # small far blob (flowers): dropped
    out = keep_person_regions(idx)
    assert out[100, 50] == 1 and out[100, 220] == 1 and out[15, 145] == 0


def test_merge_fragments_relabels_dress_patch_inside_skirt():
    from src.postprocess import merge_fragments
    classes = ["background", "upper", "lower", "dress", "dupatta", "footwear"]
    idx = np.zeros((100, 60), np.uint8)
    idx[10:45, 10:50] = 1
    idx[45:95, 10:50] = 2
    idx[60:68, 25:33] = 3            # small dress patch inside the skirt
    idx[20:30, 20:24] = 4            # thin dupatta strip on the top: must stay
    out = merge_fragments(idx, classes)
    assert out[64, 29] == 2 and out[25, 22] == 4
