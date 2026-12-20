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
