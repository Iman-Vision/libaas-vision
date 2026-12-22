import numpy as np
import pytest

gr = pytest.importorskip("gradio")

from app import app  # noqa: E402
from tests.test_seg_classical import synthetic_outfit  # noqa: E402


def rgb_outfit():
    return synthetic_outfit()[:, :, ::-1].copy()


def test_ui_builds():
    assert app.build_ui() is not None


def test_process_returns_all_outputs():
    (overlay, crops, heatmaps, swatches, catalogue, record, harmony, state,
     _, _, summary, description) = app.process(rgb_outfit(), blur=True, approach="A")
    assert "Style" in summary and "kameez" in description
    assert "Colour harmony" in harmony
    recoloured = app.studio_recolor(state, record["garments"][0]["garment"], "#1f3a93", 0.7)
    assert recoloured.shape == overlay.shape
    assert "piece" in catalogue and "Colours:" in catalogue
    assert overlay.shape == rgb_outfit().shape and overlay.dtype == np.uint8
    names = {name for _, name in crops}
    assert {"kameez", "shalwar"} <= names
    assert heatmaps == []                       # no classifier weights in tests
    assert "kameez" in swatches and "background:#" in swatches
    assert record["approach"] == "A"


def test_blur_faces_keeps_shape_and_leaves_faceless_image():
    img = synthetic_outfit()
    out = app.blur_faces(img)
    assert out.shape == img.shape and (out == img).all()   # no faces in synthetic image


def test_process_without_image_raises():
    with pytest.raises(gr.Error):
        app.process(None)
