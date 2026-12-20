import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import garment_classifier as gc  # noqa: E402
from src.gradcam import gradcam, overlay_heatmap  # noqa: E402


def test_gradcam_shape_range_and_restriction():
    torch.manual_seed(0)
    model = gc.GarmentCNN(base=8)
    crop = np.random.default_rng(0).integers(0, 255, (150, 90, 3), dtype=np.uint8)
    cam, name = gradcam(model, crop, head="type", garment="footwear")
    assert cam.shape == (150, 90) and cam.dtype == np.float32
    assert cam.min() >= 0 and cam.max() <= 1
    assert name in gc.TYPE_GROUPS["footwear"]
    cam_p, pname = gradcam(model, crop, head="pattern")
    assert pname in gc.PATTERNS
    out = overlay_heatmap(crop, cam)
    assert out.shape == crop.shape and out.dtype == np.uint8
    assert model.training            # mode restored


def test_gradcam_focuses_on_object_after_training(tmp_path):
    """A CNN trained to tell where a bright block is should look at the block."""
    torch.manual_seed(0)
    model = gc.GarmentCNN(base=8)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(0)
    imgs, labels = [], []
    for i in range(64):
        img = np.full((96, 72, 3), 255, np.uint8)
        top = i % 2 == 0
        y = rng.integers(5, 30) if top else rng.integers(60, 80)
        img[y:y + 12, 20:52] = (30, 30, 200)
        imgs.append(gc.prepare(img)); labels.append(0 if top else 1)
    x, t = torch.stack(imgs), torch.tensor(labels)
    for _ in range(40):
        lt, _ = model(x)
        loss = torch.nn.functional.cross_entropy(lt, t)
        opt.zero_grad(); loss.backward(); opt.step()
    img = np.full((96, 72, 3), 255, np.uint8); img[70:82, 20:52] = (30, 30, 200)
    cam, _ = gradcam(model, img, head="type", class_idx=1)
    assert cam[60:90].mean() > cam[0:40].mean()
