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


def test_labelled_ids_reads_mask_names(tmp_path):
    for n in ("pk_00012.png", "pk_09999.png", "notes.txt"):
        (tmp_path / n).write_bytes(b"")
    assert dp.labelled_ids(tmp_path) == {12, 9999}
    assert dp.labelled_ids(tmp_path / "missing") == set()


def test_grow_splits_keeps_old_test_set():
    old = {"train": ["a.jpg", "b.jpg"], "val": ["c.jpg"], "test": ["d.jpg"]}
    names = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"] + [f"n{i}.jpg" for i in range(20)]
    s = dp.grow_splits(names, old)
    assert "d.jpg" in s["test"] and "c.jpg" in s["val"] and {"a.jpg", "b.jpg"} <= set(s["train"])
    assert sorted(sum(s.values(), [])) == sorted(names)
