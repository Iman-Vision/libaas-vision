from src.make_splits import check_no_leak, group_by_brand, split_groups

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def fake_rows():
    rows = []
    sizes = {"khaadi": 30, "sapphire": 25, "gulahmed": 20, "alkaram": 15, "nishat": 12,
             "limelight": 10, "bonanza": 8, "jdot": 6, "ethnic": 5, "maria b": 4}
    for brand, n in sizes.items():
        rows += [{"filename": f"{brand}_{i}.jpg", "brand": brand} for i in range(n)]
    rows += [{"filename": f"team_{i}.jpg", "brand": ""} for i in range(15)]
    return rows


def test_every_image_in_exactly_one_split():
    rows = fake_rows()
    splits = split_groups(group_by_brand(rows), RATIOS)
    all_files = sum(splits.values(), [])
    assert sorted(all_files) == sorted(r["filename"] for r in rows)


def test_no_brand_in_two_splits_and_sizes_close():
    rows = fake_rows()
    groups = group_by_brand(rows)
    splits = split_groups(groups, RATIOS)
    check_no_leak(splits, groups)
    total = len(rows)
    for split, ratio in RATIOS.items():
        assert abs(len(splits[split]) / total - ratio) < 0.06, split


def test_brand_names_case_insensitive_and_brandless_separate():
    rows = [{"filename": "a.jpg", "brand": "Khaadi"}, {"filename": "b.jpg", "brand": "khaadi "},
            {"filename": "c.jpg", "brand": ""}, {"filename": "d.jpg", "brand": ""}]
    groups = group_by_brand(rows)
    assert groups["brand:khaadi"] == ["a.jpg", "b.jpg"]
    assert len(groups) == 3


def test_deterministic():
    groups = group_by_brand(fake_rows())
    assert split_groups(groups, RATIOS, seed=1) == split_groups(groups, RATIOS, seed=1)
