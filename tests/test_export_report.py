from src import export_report as er


def test_export_title_page_embeds_and_drops_missing_images(tmp_path):
    (tmp_path / "fig.png").write_bytes(b"\x89PNG fake")
    src = tmp_path / "r.md"
    src.write_text("# Libaas Vision: A subtitle\n\n**Team:** A, B\n\n---\n\n## 1. Intro\n\n"
                   "![Here](fig.png)\n\n![Missing](nope.png)\n\n<!-- auto:seg -->\n| a |\n|---|\n"
                   "| 1 |\n<!-- /auto -->\n", encoding="utf-8")
    html = er.export(src, tmp_path / "r.html").read_text(encoding="utf-8")
    assert 'class="title-page"' in html and "A subtitle" in html and "<b>Team:</b>" in html \
        or "<strong>Team:</strong>" in html
    assert html.count("<img") == 1 and "Missing" not in html
    assert "<table>" in html and "auto:" not in html
