"""Export report/report.md to a single self-contained, print-ready HTML file.

    python -m src.export_report        # writes report/report.html and report/report.pdf

Figures are embedded (base64), so the file can be emailed or uploaded on its own. Open it in a
browser and print to PDF (Ctrl+P, "Save as PDF"): the title page, page breaks and margins are set
for A4. A figure whose PNG does not exist yet (e.g. the U-Net training curve before training)
is left out instead of showing a broken image.
"""

import base64
import re
from pathlib import Path

import markdown

from src.config import REPO_ROOT

SRC = REPO_ROOT / "report" / "report.md"
OUT = REPO_ROOT / "report" / "report.html"

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Segoe UI", Calibri, Arial, sans-serif; color: #191919; line-height: 1.5;
       max-width: 860px; margin: 24px auto; padding: 0 18px; font-size: 11pt; }
h1 { font-size: 22pt; } h2 { font-size: 15pt; border-bottom: 2px solid #8e2c57;
     padding-bottom: 3px; margin-top: 28px; page-break-after: avoid; }
h3 { font-size: 12pt; color: #5b1a3a; page-break-after: avoid; }
table { border-collapse: collapse; margin: 10px 0; font-size: 9.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #d0d0d0; padding: 4px 7px; text-align: left; }
th { background: #f6eef2; }
img { max-width: 100%; display: block; margin: 12px auto; page-break-inside: avoid; }
figure { margin: 14px 0; page-break-inside: avoid; }
figcaption { text-align: center; font-size: 9pt; color: #666; }
code { background: #f3f3f3; padding: 0 3px; border-radius: 3px; font-size: 9.5pt; }
pre { background: #f6f6f6; padding: 8px; overflow-x: auto; font-size: 9pt; }
.title-page { height: 245mm; display: flex; flex-direction: column; justify-content: center;
              text-align: center; page-break-after: always; }
.title-page .t { font-size: 26pt; font-weight: 700; color: #5b1a3a; margin-bottom: 10px; }
.title-page .s { font-size: 14pt; color: #444; margin-bottom: 40px; }
.title-page .m { font-size: 12pt; line-height: 1.9; }
@media print { body { margin: 0; max-width: none; } a { color: inherit; text-decoration: none; } }
"""


def embed_images(md_text, base):
    def sub(m):
        alt, rel = m.group(1), m.group(2)
        path = (base / rel).resolve()
        if not path.exists():
            return ""
        data = base64.b64encode(path.read_bytes()).decode()
        return (f'<figure><img alt="{alt}" src="data:image/png;base64,{data}">'
                f"<figcaption>{alt}</figcaption></figure>")
    return re.sub(r"!\[([^\]]*)\]\(([^)]+\.png)\)", sub, md_text)


def title_page(md_text):
    """Turn the first heading and the bold metadata lines under it into a title page."""
    lines = md_text.splitlines()
    title = lines[0].lstrip("# ").strip()
    meta, i = [], 1
    while i < len(lines) and not lines[i].startswith("---"):
        if lines[i].strip():
            meta.append(markdown.markdown(lines[i].strip())[3:-4])
        i += 1
    main, _, sub = title.partition(": ")
    page = (f'<div class="title-page"><div class="t">{main}</div><div class="s">{sub}</div>'
            f'<div class="m">{"<br>".join(meta)}</div></div>')
    return page, "\n".join(lines[i + 1:])


def export(src=SRC, out=OUT):
    text = src.read_text(encoding="utf-8")
    text = re.sub(r"<!-- /?auto(:\w+)? -->\n?", "", text)          # table markers
    page, body = title_page(text)
    body = embed_images(body, src.parent)
    html_body = markdown.markdown(body, extensions=["tables", "fenced_code", "sane_lists"])
    out.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Libaas Vision '
                   f"report</title><style>{CSS}</style></head><body>{page}{html_body}</body></html>",
                   encoding="utf-8")
    return out


BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            "/usr/bin/google-chrome", "/usr/bin/chromium"]


def to_pdf(html_path):
    """Print the HTML to PDF with a headless Chrome/Edge, if one is installed."""
    import subprocess
    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    if browser is None:
        return None
    pdf = html_path.with_suffix(".pdf")
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html_path.resolve().as_uri()],
                   capture_output=True, timeout=120)
    return pdf if pdf.exists() else None


def main():
    html_path = export()
    pdf = to_pdf(html_path)
    print(f"Wrote {html_path}" + (f" and {pdf}" if pdf else
          "  (no Chrome/Edge found: open it and press Ctrl+P > Save as PDF)"))


if __name__ == "__main__":
    main()
