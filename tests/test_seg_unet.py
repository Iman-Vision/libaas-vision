import numpy as np
import pytest

torch = pytest.importorskip("torch")
import cv2  # noqa: E402

from src import seg_unet as su  # noqa: E402


def test_unet_output_shape_and_size():
    model = su.UNet().eval()
    x = torch.randn(2, 3, *su.INPUT_SIZE)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, len(su.CLASSES), *su.INPUT_SIZE)
    assert su.count_parameters(model) < 10_000_000   # small model for a small dataset


def test_unet_handles_odd_size():
    with torch.no_grad():
        y = su.UNet(base=8).eval()(torch.randn(1, 3, 101, 67))
    assert y.shape[-2:] == (101, 67)


def test_letterbox_keeps_mask_aligned():
    img = np.zeros((600, 300, 3), np.uint8)
    mask = np.zeros((600, 300), np.uint8); mask[:300] = 1
    out_img, out_mask, (top, left, nh, nw) = su.letterbox(img, mask)
    assert out_img.shape[:2] == su.INPUT_SIZE and out_mask.shape == su.INPUT_SIZE
    assert set(np.unique(out_mask)) <= {0, 1}
    assert out_mask[top + 5, left + nw // 2] == 1 and out_mask[top + nh - 5, left + nw // 2] == 0


def test_augment_keeps_labels_valid():
    rng = np.random.default_rng(0)
    img = np.full((*su.INPUT_SIZE, 3), 120, np.uint8)
    mask = np.zeros(su.INPUT_SIZE, np.uint8); mask[100:300, 60:200] = 3
    a_img, a_mask = su.augment(img, mask, rng)
    assert a_img.shape == img.shape and a_mask.shape == mask.shape
    assert set(np.unique(a_mask)) <= {0, 3}


def test_dataset_reads_split(tmp_path):
    (tmp_path / "img").mkdir(); (tmp_path / "mask").mkdir()
    for name in ["a", "b"]:
        cv2.imwrite(str(tmp_path / "img" / f"{name}.jpg"), np.full((200, 100, 3), 90, np.uint8))
    cv2.imwrite(str(tmp_path / "mask" / "a.png"), np.ones((200, 100), np.uint8))
    (tmp_path / "train.txt").write_text("a.jpg\nb.jpg\n")
    ds = su.OutfitDataset(tmp_path / "train.txt", tmp_path / "img", tmp_path / "mask", train=True)
    assert len(ds) == 1                      # b.jpg has no mask
    x, y = ds[0]
    assert x.shape == (3, *su.INPUT_SIZE) and y.shape == su.INPUT_SIZE and y.dtype == torch.long
    assert su.class_pixel_counts(ds)[1] > 0


def _toy_dataset(tmp_path, n=6):
    (tmp_path / "img").mkdir(); (tmp_path / "mask").mkdir()
    names = []
    for i in range(n):
        img = np.full((96, 64, 3), 150, np.uint8)
        mask = np.zeros((96, 64), np.uint8)
        img[10:50, 16:48] = (40, 40, 200); mask[10:50, 16:48] = 1     # kameez
        img[50:85, 20:44] = (235, 235, 235); mask[50:85, 20:44] = 2   # shalwar
        img[85:94, 18:46] = (20, 20, 20); mask[85:94, 18:46] = 5      # footwear
        cv2.imwrite(str(tmp_path / "img" / f"{i}.png"), img)
        cv2.imwrite(str(tmp_path / "mask" / f"{i}.png"), mask)
        names.append(f"{i}.png")
    (tmp_path / "split.txt").write_text("\n".join(names))
    return tmp_path


def test_dice_loss_perfect_prediction_near_zero():
    target = torch.zeros(1, 8, 8, dtype=torch.long); target[0, 2:6, 2:6] = 2
    logits = torch.nn.functional.one_hot(target, 6).permute(0, 3, 1, 2).float() * 50
    assert su.dice_loss(logits, target).item() < 0.05


def test_training_learns_toy_data_and_segment_works(tmp_path):
    from src.train_unet import train
    d = _toy_dataset(tmp_path)
    ds = su.OutfitDataset(d / "split.txt", d / "img", d / "mask", train=False, size=(96, 64))
    torch.manual_seed(0)
    best, history = train(ds, ds, d / "unet.pt", epochs=40, batch=3, lr=3e-3, base=8,
                          device="cpu", workers=0, history_path=d / "hist.csv")
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert best > 0.6
    model = su.load_model(d / "unet.pt")
    img = cv2.imread(str(d / "img" / "0.png"))
    pred = su.segment(img, model, size=(96, 64))
    assert pred.shape == (96, 64) and pred.dtype == np.uint8
    assert pred[30, 32] == 1 and pred[70, 32] == 2


def test_dataset_prefers_hand_mask_over_teacher(tmp_path):
    for d in ("img", "hand", "teacher"):
        (tmp_path / d).mkdir()
    for name in ("a", "b", "c"):
        cv2.imwrite(str(tmp_path / "img" / f"{name}.jpg"), np.full((64, 48, 3), 90, np.uint8))
    cv2.imwrite(str(tmp_path / "hand" / "a.png"), np.full((64, 48), 2, np.uint8))
    cv2.imwrite(str(tmp_path / "teacher" / "a.png"), np.full((64, 48), 1, np.uint8))
    cv2.imwrite(str(tmp_path / "teacher" / "b.png"), np.full((64, 48), 1, np.uint8))
    (tmp_path / "s.txt").write_text("a.jpg\nb.jpg\nc.jpg\n")
    ds = su.OutfitDataset(tmp_path / "s.txt", tmp_path / "img",
                          [tmp_path / "hand", tmp_path / "teacher"], size=(64, 48))
    assert ds.items == ["a.jpg", "b.jpg"]                  # c has no mask at all
    assert int(ds[0][1].max()) == 2 and int(ds[1][1].max()) == 1


def test_training_resumes_from_saved_state(tmp_path):
    import torch
    from torch.utils.data import TensorDataset
    from src import train_unet
    x = torch.rand(4, 3, 64, 64)
    y = torch.randint(0, 6, (4, 64, 64))
    ds = TensorDataset(x, y)
    out = tmp_path / "unet.pt"
    train_unet.class_pixel_counts = lambda d, n_classes=6, **k: np.ones(n_classes, np.int64)
    best1, hist1 = train_unet.train(ds, ds, out, epochs=2, batch=2, base=8, device="cpu",
                                    workers=0)
    assert train_unet.state_path(out).exists() and len(hist1) == 2
    best2, hist2 = train_unet.train(ds, ds, out, epochs=3, batch=2, base=8, device="cpu",
                                    workers=0)
    assert [h["epoch"] for h in hist2] == [1, 2, 3]      # continued, not restarted


def test_train_scores_each_validation_set(tmp_path):
    import torch
    from torch.utils.data import TensorDataset
    from src import train_unet
    ds = TensorDataset(torch.rand(4, 3, 64, 64), torch.randint(0, 6, (4, 64, 64)))
    train_unet.class_pixel_counts = lambda d, n_classes=6, **k: np.ones(n_classes, np.int64)
    best, hist = train_unet.train(ds, {"atr": ds, "pk": ds}, tmp_path / "u.pt", epochs=1,
                                  batch=2, base=8, device="cpu", workers=0)
    assert "val_miou_atr" in hist[0] and "val_miou_pk" in hist[0]
    assert abs(hist[0]["val_miou"] - (hist[0]["val_miou_atr"] + hist[0]["val_miou_pk"]) / 2) < 1e-9


def test_merge_lut_folds_dress_into_upper():
    import numpy as np
    from src.classes import merge_lut
    cfg = {"classes": ["background", "upper", "lower", "dress", "dupatta", "footwear"],
           "merge_classes": {"dress": "upper"}}
    lut = merge_lut(cfg)
    assert lut[np.array([0, 1, 2, 3, 4, 5])].tolist() == [0, 1, 2, 1, 4, 5]
    assert merge_lut({"classes": cfg["classes"]}) is None


def test_absent_class_gets_zero_weight():
    import numpy as np
    from src.seg_unet import class_weights_from_counts
    w = class_weights_from_counts(np.array([1000, 100, 100, 0, 10, 10]))
    assert w[3] == 0 and abs(float(w[w > 0].mean()) - 1) < 1e-5
