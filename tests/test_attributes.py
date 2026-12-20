import numpy as np

from src import attributes as at

CLASSES = ["background", "kameez", "shalwar", "dupatta", "footwear"]


def test_name_colour_basic():
    assert at.name_colour((25, 35, 95)) == "Navy Blue"
    assert at.name_colour((120, 20, 35)) == "Maroon"
    assert at.name_colour((250, 250, 250)) == "White"
    assert at.name_colour((210, 165, 35)) == "Mustard"
    assert at.name_colour((30, 118, 200)) == "Blue"


def test_noisy_flat_colour_gives_one_name():
    rng = np.random.default_rng(0)
    img = np.clip(np.full((60, 60, 3), (200, 118, 30), float) + rng.normal(0, 4, (60, 60, 3)),
                  0, 255).astype(np.uint8)
    cols = at.dominant_colours(img, np.ones((60, 60), bool))
    assert len(cols) == 1 and cols[0]["name"] == "Blue"


def test_dominant_colours_shares():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, :70] = (40, 20, 115)     # maroon (BGR)
    img[:, 70:] = (180, 225, 240)   # cream  (BGR)
    mask = np.ones((100, 100), bool)
    cols = at.dominant_colours(img, mask, k=3)
    assert cols[0]["name"] == "Maroon" and abs(cols[0]["share"] - 0.7) < 0.02
    assert cols[1]["name"] == "Cream"
    assert abs(sum(c["share"] for c in cols) - 1) < 0.01


def test_dominant_colours_only_masked_and_empty():
    img = np.zeros((50, 50, 3), np.uint8); img[:25] = (200, 80, 40)   # blue top (BGR)
    mask = np.zeros((50, 50), bool); mask[:25] = True
    cols = at.dominant_colours(img, mask)
    assert len(cols) == 1 and cols[0]["name"] == "Blue"
    assert at.dominant_colours(img, np.zeros((50, 50), bool)) == []


def test_garment_colours():
    img = np.full((40, 40, 3), 245, np.uint8)
    idx = np.zeros((40, 40), np.uint8); idx[:20] = 1; idx[20:] = 2
    img[:20] = (20, 20, 20)
    out = at.garment_colours(img, idx, CLASSES)
    assert set(out) == {"kameez", "shalwar"}
    assert out["kameez"][0]["name"] == "Black" and out["shalwar"][0]["name"] == "White"


def test_vlm_prompt_lists_only_that_garments_types():
    prompt = at.vlm_tag_prompt("footwear")
    assert "heels" in prompt and "kurta" not in prompt


def test_parse_vlm_tags():
    assert at.parse_vlm_tags('```json\n{"type": "Kurta", "pattern": "Printed"}\n```', "kameez") == \
        {"type": "kurta", "pattern": "printed"}
    assert at.parse_vlm_tags('{"type": "leggings", "pattern": "plain"}', "shalwar") == \
        {"type": "churidar/leggings", "pattern": None}
    assert at.parse_vlm_tags("I am not sure", "dupatta") == {"type": None, "pattern": None}
