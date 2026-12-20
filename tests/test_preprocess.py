import numpy as np

from src.preprocess import bilateral, clahe_lab, enhance, resize_max_side


def test_resize_keeps_aspect_and_never_upscales():
    img = np.zeros((1600, 800, 3), np.uint8)
    out, scale = resize_max_side(img, 768)
    assert out.shape[:2] == (768, 384) and scale == 0.48
    small = np.zeros((100, 50, 3), np.uint8)
    out, scale = resize_max_side(small, 768)
    assert out.shape == small.shape and scale == 1.0


def test_bilateral_reduces_noise_but_keeps_edge():
    rng = np.random.default_rng(0)
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, 32:] = 200
    noisy = np.clip(img + rng.normal(0, 15, img.shape), 0, 255).astype(np.uint8)
    out = bilateral(noisy)
    assert out[:, 5:25].std() < noisy[:, 5:25].std()
    assert out[:, 40:].mean() - out[:, :24].mean() > 150  # edge still sharp


def test_clahe_raises_contrast_of_dark_image():
    rng = np.random.default_rng(0)
    img = rng.integers(20, 60, (64, 64, 3), dtype=np.uint8)
    out = clahe_lab(img)
    assert out.std() > img.std()


def test_enhance_shape_and_dtype():
    img = np.full((1000, 500, 3), 128, np.uint8)
    out, scale = enhance(img)
    assert out.dtype == np.uint8 and max(out.shape[:2]) == 768


def test_expand_box_clipped_to_image():
    from src.preprocess import expand_box
    assert expand_box((10, 10, 110, 210), (220, 120)) == (2, 0, 118, 220)


def test_no_person_falls_back_to_full_image():
    from src.preprocess import crop_person, preprocess
    blank = np.full((400, 200, 3), 230, np.uint8)
    crop, box, detected = crop_person(blank)
    assert not detected and box == (0, 0, 200, 400) and crop.shape == blank.shape
    out = preprocess(blank)
    assert set(out) == {"image", "full", "box", "detected", "scale"}
