import numpy as np
import pytest

torch = pytest.importorskip("torch")
import cv2  # noqa: E402

from src import garment_classifier as gc  # noqa: E402


def test_pattern_from_name():
    assert gc.pattern_from_name("Libas Women Pink Printed Kurta") == "printed"
    assert gc.pattern_from_name("Biba Women Embroidered Kurta") == "embroidered"
    assert gc.pattern_from_name("Men Striped Shirt") == "striped"
    assert gc.pattern_from_name("Checked Casual Shirt") == "checked"
    assert gc.pattern_from_name("Solid Navy Leggings") == "solid"
    assert gc.pattern_from_name("Women Black Heels") is None


def test_type_mapping_groups():
    assert gc.ARTICLE_TO_TYPE["Kurtis"] == "kurta"
    assert gc.ARTICLE_TO_TYPE["Churidar"] == "churidar/leggings"
    assert all(gc.TYPES[i] in gc.TYPE_GROUPS["footwear"] for i in gc.GARMENT_TYPES["footwear"])


def _fake_fpi(tmp_path, per_type=6):
    img_dir = tmp_path / "images"; img_dir.mkdir()
    lines = ["id,gender,masterCategory,subCategory,articleType,baseColour,season,year,usage,productDisplayName"]
    looks = {"Kurtas": ((40, 40, 200), "Printed Kurta"), "Heels": ((20, 20, 20), "Black Heels, Party"),
             "Salwar": ((235, 235, 235), "Solid Salwar")}
    i = 0
    for art, (colour, name) in looks.items():
        for _ in range(per_type):
            img = np.full((80, 60, 3), 255, np.uint8)
            if art == "Heels":
                img[55:75, 10:50] = colour
            elif art == "Kurtas":
                img[5:75, 12:48] = colour
            else:
                img[5:75, 20:28] = colour; img[5:75, 32:40] = colour
            cv2.imwrite(str(img_dir / f"{i}.jpg"), img)
            lines.append(f"{i},Women,Apparel,Topwear,{art},Red,Summer,2012,Ethnic,{name}")
            i += 1
    lines.append("999,Women,Apparel,Bags,Handbags,Red,Summer,2012,Casual,Bag")   # unmapped type
    (tmp_path / "styles.csv").write_text("\n".join(lines))
    return tmp_path


def test_read_styles_handles_commas_and_unmapped(tmp_path):
    d = _fake_fpi(tmp_path)
    items = gc.read_styles(d / "styles.csv", d / "images")
    assert len(items) == 18
    heels = [it for it in items if gc.TYPES[it[1]] == "heels"]
    assert heels and all(it[2] == gc.IGNORE for it in heels)   # "Black Heels, Party": no pattern


def test_cnn_shapes_and_predict_respects_garment():
    model = gc.GarmentCNN(base=8).eval()
    t, p = model(torch.randn(2, 3, *gc.INPUT_SIZE))
    assert t.shape == (2, len(gc.TYPES)) and p.shape == (2, len(gc.PATTERNS))
    out = gc.predict(model, np.full((200, 120, 3), 128, np.uint8), garment="footwear")
    assert out["type"] in gc.TYPE_GROUPS["footwear"] and out["pattern"] in gc.PATTERNS


def test_cnn_and_svm_learn_toy_data(tmp_path):
    from src.train_classifier import cnn_predict, scores, train_cnn
    from torch.utils.data import DataLoader
    d = _fake_fpi(tmp_path, per_type=10)
    items = gc.read_styles(d / "styles.csv", d / "images")
    best = train_cnn(items, items, d / "cnn.pt", epochs=15, batch=10, lr=5e-3, base=8,
                     device="cpu", workers=0)
    assert best > 0.9
    model = gc.load_cnn(d / "cnn.pt")
    pred = cnn_predict(model, DataLoader(gc.GarmentDataset(items), batch_size=10), torch.device("cpu"))
    assert scores(pred["tt"], pred["t"], len(gc.TYPES))["accuracy"] > 0.9

    clf = gc.train_svm(items, 1)
    feats = np.array([gc.classical_features(cv2.imread(i[0])) for i in items])
    assert (clf.predict(feats) == np.array([i[1] for i in items])).mean() > 0.9


def test_cap_per_type():
    from src.train_classifier import cap_per_type
    items = [("a", 0, -1)] * 10 + [("b", 1, -1)] * 3
    out = cap_per_type(items, 4)
    assert sum(i[1] == 0 for i in out) == 4 and sum(i[1] == 1 for i in out) == 3
    assert cap_per_type(items, 0) == items


def test_outfit_style():
    assert gc.outfit_style(["kurta", "shalwar", "dupatta"]) == "Eastern"
    assert gc.outfit_style(["t-shirt", "jeans", "shoes"]) == "Western"
    assert gc.outfit_style(["kurta", "jeans"]) == "Fusion"
    assert gc.outfit_style(["shoes"]) is None
    assert set(gc.TYPE_STYLE) <= set(gc.TYPES)


def test_display_names_follow_style():
    from src.classes import display_name
    assert display_name("upper", "Eastern") == "kameez"
    assert display_name("upper", "Western") == "top"
    assert display_name("dupatta") == "dupatta/scarf"
