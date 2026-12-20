import numpy as np

from src import seg_classical as sc

H, W = 400, 240
# Synthetic outfit on a grey backdrop: rows are fractions of the image height.
TOP, HEM, ANKLE, BOTTOM = 40, 230, 360, 385      # head..hem, hem..ankle, ankle..feet
X1, X2 = 70, 170


def synthetic_outfit(with_dupatta=True):
    rng = np.random.default_rng(0)
    img = np.full((H, W, 3), (150, 150, 150), np.uint8)
    img[TOP:HEM, X1:X2] = (40, 40, 200)            # red kameez (BGR)
    if with_dupatta:
        img[TOP + 10:TOP + 60, X1:X2] = (200, 120, 30)   # blue dupatta over shoulders
    img[HEM:ANKLE, X1 + 15:X2 - 15] = (235, 235, 235)    # white shalwar
    img[ANKLE:BOTTOM, X1 + 10:X2 - 10] = (20, 20, 20)    # black shoes
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def truth_person():
    m = np.zeros((H, W), bool)
    m[TOP:HEM, X1:X2] = True
    m[HEM:ANKLE, X1 + 15:X2 - 15] = True
    m[ANKLE:BOTTOM, X1 + 10:X2 - 10] = True
    return m


def test_grabcut_finds_person():
    fg = sc.grabcut_person(synthetic_outfit(), box=(55, 25, 185, 395))
    assert iou(fg, truth_person()) > 0.85


def test_grabcut_without_box():
    fg = sc.grabcut_person(synthetic_outfit())
    assert iou(fg, truth_person()) > 0.8


def test_split_finds_hem_and_ankle():
    img = synthetic_outfit(with_dupatta=False)
    fg = truth_person()
    masks, rows = sc.split_body(img, fg)
    assert abs(rows["hem"] - HEM) <= 4
    assert abs(rows["ankle"] - ANKLE) <= 4
    assert masks["lower"][300, 120] and masks["footwear"][375, 120]
    assert masks["upper"][150, 120] and not masks["upper"][TOP + 5, 120]  # head band


def test_split_falls_back_to_proportions_on_flat_colour():
    img = np.full((H, W, 3), 100, np.uint8)
    fg = np.zeros((H, W), bool); fg[0:400, 50:150] = True
    _, rows = sc.split_body(img, fg)
    assert rows["hem"] == int(0.60 * 400) and rows["ankle"] == int(0.94 * 400)


def test_dupatta_separated_from_kameez():
    img = synthetic_outfit(with_dupatta=True)
    masks, rows = sc.split_body(img, truth_person())
    kameez, dupatta = sc.separate_dupatta(img, masks["upper"], rows)
    truth = np.zeros((H, W), bool); truth[TOP + 10:TOP + 60, X1:X2] = True
    truth &= masks["upper"]
    assert iou(dupatta, truth) > 0.9
    assert kameez[180, 120] and not kameez[TOP + 30, 120]


def test_no_dupatta_reported_when_absent():
    img = synthetic_outfit(with_dupatta=False)
    masks, rows = sc.split_body(img, truth_person())
    _, dupatta = sc.separate_dupatta(img, masks["upper"], rows)
    assert not dupatta.any()


def test_clean_removes_specks_and_fills_gaps():
    m = np.zeros((50, 50), bool); m[10:40, 10:40] = True
    m[25, 25] = False          # pinhole
    m[2, 2] = True             # speck
    out = sc.clean(m)
    assert out[25, 25] and not out[2, 2]


def test_segment_end_to_end():
    img = synthetic_outfit(with_dupatta=True)
    index, info = sc.segment(img, box=(55, 25, 185, 395))
    assert index.shape == (H, W) and index.dtype == np.uint8
    assert index[5, 5] == 0                      # background
    assert index[180, 120] == 1                  # kameez
    assert index[TOP + 52, 120] == 4             # dupatta (below the head band)
    assert index[300, 120] == 2                  # shalwar
    assert index[375, 120] == 5                  # footwear


def test_skin_mask_finds_skin_not_garments():
    img = np.zeros((20, 30, 3), np.uint8)
    img[:, :10] = (120, 150, 210)     # skin tone (BGR)
    img[:, 10:20] = (40, 40, 200)     # red fabric
    img[:, 20:] = (200, 120, 30)      # blue fabric
    m = sc.skin_mask(img)
    assert m[10, 5] and not m[10, 15] and not m[10, 25]


def test_beige_garment_is_not_removed_as_skin():
    img = np.full((H, W, 3), (150, 150, 150), np.uint8)
    img[TOP:HEM, X1:X2] = (120, 150, 210)                   # peach kameez (skin-like colour)
    img[HEM:ANKLE, X1 + 15:X2 - 15] = (235, 235, 235)
    img[ANKLE:BOTTOM, X1 + 10:X2 - 10] = (20, 20, 20)
    index, _ = sc.segment(img, box=(55, 25, 185, 395))
    assert index[180, 120] == 1                              # still upper
