from src import download_pk as dp


def test_sample_is_fixed_and_in_range():
    a, b = dp.sample_ids(50), dp.sample_ids(50)
    assert a == b and len(set(a)) == 50 and min(a) >= 1 and max(a) <= dp.TOTAL


def test_split_names_disjoint_70_15_15():
    names = [f"pk_{i:05d}.jpg" for i in range(100)]
    s = dp.split_names(names)
    assert [len(s[k]) for k in ("train", "val", "test")] == [70, 15, 15]
    assert not (set(s["train"]) & set(s["test"])) and sorted(sum(s.values(), [])) == sorted(names)


def test_bigger_sample_contains_smaller():
    assert set(dp.sample_ids(800)) <= set(dp.sample_ids(4000))
