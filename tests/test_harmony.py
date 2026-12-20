from src.harmony import outfit_harmony, pair_relation, suggest_colours


def test_pair_rules():
    assert pair_relation((20, 20, 20), (200, 30, 40))[0] == "neutral"
    assert pair_relation((200, 30, 40), (40, 160, 60))[0] in ("complementary", "triadic")  # red/green
    assert pair_relation((200, 30, 40), (240, 120, 30))[0] in ("analogous", "monochrome")
    assert pair_relation((200, 30, 40), (60, 60, 200))[0] in ("triadic", "clash")


def test_outfit_harmony_verdicts():
    good = outfit_harmony({"upper": "Maroon", "lower": "Cream", "dupatta": "Gold"})
    assert good["score"] >= 80 and len(good["pairs"]) == 3
    single = outfit_harmony({"upper": "Red"})
    assert single["score"] is None


def test_suggest_colours_explains():
    sug = suggest_colours({"upper": "Maroon", "lower": "Cream"}, "dupatta", top=5)
    assert len(sug) == 5
    assert all(0 <= s <= 100 and " with the " in why for _, s, why in sug)
    neutral_names = {"Black", "White", "Grey", "Silver", "Off White", "Cream", "Beige"}
    assert sum(name in neutral_names for name, _, _ in sug) <= 2
    # with a neutral top every candidate still gets a full, varied list
    assert len(suggest_colours({"upper": "Grey", "lower": "Blue"}, "dupatta", top=5)) == 5
