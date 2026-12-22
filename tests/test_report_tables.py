from src import report_tables as rt


def test_fill_regenerates_marked_tables(tmp_path, monkeypatch):
    res = tmp_path / "results"; res.mkdir()
    (res / "segmentation_atr.csv").write_text(
        "approach,images,miou,miou_garments,pixel_accuracy,iou_upper,iou_lower,iou_dress,"
        "iou_dupatta,iou_footwear\nB,300,0.5,0.4,0.9,0.6,0.5,0.3,0.1,0.4\n", encoding="utf-8")
    (res / "speed.csv").write_text("approach,device,seconds_mean,fps\nB,CPU (x),0.25,4.0\n",
                                   encoding="utf-8")
    monkeypatch.setattr(rt, "RESULTS", res)
    text = "intro\n<!-- auto:seg -->\nold\n<!-- /auto -->\nmid\n<!-- auto:speed -->\n<!-- /auto -->\n"
    out = rt.fill(text)
    assert "old" not in out and "intro" in out and "mid" in out
    assert "| **Our U-Net (scratch)** | 0.500 | 0.400 | 0.900 |" in out
    assert "300 images" in out
    assert "| **Our U-Net (scratch)** |  |  | 0.250 | 4.0 |" in out
    assert "| Baseline 1: classical, with skin removal |  |" in out   # missing rows stay empty
