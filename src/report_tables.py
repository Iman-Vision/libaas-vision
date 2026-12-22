"""Fill the report's results tables from results/*.csv.

Every table in report/report.md that sits between `<!-- auto:NAME -->` and `<!-- /auto -->`
is regenerated, so after a new training or evaluation run one command updates the report:

    python -m src.report_tables            # rewrite the tables in report/report.md
    python -m src.report_tables --print    # only print them

Missing results leave a row empty instead of failing, so the report is always complete.
"""

import argparse
import csv
import re
from pathlib import Path

from src.config import REPO_ROOT

RESULTS = REPO_ROOT / "results"
REPORT = REPO_ROOT / "report" / "report.md"
GARMENTS = ["upper", "lower", "dress", "dupatta", "footwear"]
METHOD = {"A": "Baseline 1: classical", "B": "**Our U-Net (scratch)**",
          "C": "Baseline 2: VLM teacher"}


def read_csv(name):
    path = RESULTS / name
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(v, digits=3):
    if v in (None, ""):
        return ""
    try:
        return f"{float(v):.{digits}f}"
    except ValueError:
        return str(v)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def seg_row(label, r):
    return [label] + [fmt(r.get(k)) for k in ("miou", "miou_garments", "pixel_accuracy")] + \
        [fmt(r.get(f"iou_{g}")) for g in GARMENTS]


def seg_table():
    """ATR (western) test photos. If the U-Net was later fine-tuned on Pakistani photos, the
    ATR-only model's row comes from segmentation_atr_before_pk.csv."""
    rows = {r["approach"]: r for r in read_csv("segmentation_atr.csv")}
    before_pk = {r["approach"]: r for r in read_csv("segmentation_atr_before_pk.csv")}
    no_skin = read_csv("segmentation_atr_A_before_skin.csv")
    out = []
    if no_skin:
        out.append(seg_row("Baseline 1: classical, no skin removal", no_skin[0]))
    out.append(seg_row("Baseline 1: classical, with skin removal", rows.get("A", {})))
    if before_pk:
        out.append(seg_row("**Our U-Net, ATR only**", before_pk.get("B", {})))
        out.append(seg_row("Our U-Net, ATR + Pakistani teacher labels", rows.get("B", {})))
    else:
        out.append(seg_row(METHOD["B"], rows.get("B", {})))
    if "C" in rows:
        out.append(seg_row(METHOD["C"], rows["C"]))
    n = next((r["images"] for r in rows.values() if r.get("images")), "200")
    head = ["Method", "mIoU", "Garment mIoU", "Pixel acc."] + GARMENTS
    return f"ATR test split, {n} images:\n\n" + table(head, out)


def pk_table():
    """Pakistani test photos (teacher masks as reference): before vs after teacher labels."""
    before = {r["approach"]: r for r in read_csv("segmentation_pk_before.csv")}
    after = {r["approach"]: r for r in read_csv("segmentation_pk.csv")}

    def row(label, r):
        return [label] + [fmt(r.get(k)) for k in ("miou", "miou_garments", "pixel_accuracy")] + \
            [fmt(r.get(f"iou_{g}")) for g in GARMENTS]
    out = [row("Baseline 1: classical", before.get("A", after.get("A", {}))),
           row("Our U-Net, ATR only (western)", before.get("B", {})),
           row("**Our U-Net, ATR + Pakistani teacher labels**",
               after.get("B", {}) if before else {})]
    n = next((r["images"] for r in list(after.values()) + list(before.values())
              if r.get("images")), "")
    head = ["Method", "mIoU", "Garment mIoU", "Pixel acc."] + GARMENTS
    return (f"Pakistani brand photos, test split{f' ({n} images)' if n else ''}, scored against "
            "the teacher's masks:\n\n" + table(head, out))


def classifier_table():
    rows = read_csv("classifier.csv")
    get = {(r["model"], r["task"]): r for r in rows}
    out = []
    for label, model in [("**Our CNN (scratch)**", "GarmentCNN (scratch)"),
                         ("HOG + SVM", "HOG + SVM")]:
        t, p = get.get((model, "type"), {}), get.get((model, "pattern"), {})
        out.append([label, fmt(t.get("accuracy")), fmt(t.get("macro_f1")),
                    fmt(p.get("accuracy")), fmt(p.get("macro_f1"))])
    n = next((r["n"] for r in rows if r.get("n")), "")
    note = f"Fashion Product Images test split ({n} images):\n\n" if n else ""
    return note + table(["Model", "Type acc.", "Type macro-F1", "Pattern acc.",
                         "Pattern macro-F1"], out)


def speed_table():
    rows = read_csv("speed.csv")
    out = []
    for code in ("A", "B", "C"):
        if code == "C" and not any(r["approach"] == "C" for r in rows):
            continue
        gpu = next((r for r in rows if r["approach"] == code and not r["device"].startswith("CPU")), {})
        cpu = next((r for r in rows if r["approach"] == code and r["device"].startswith("CPU")), {})
        out.append([METHOD[code], fmt(gpu.get("seconds_mean")), fmt(gpu.get("fps"), 1),
                    fmt(cpu.get("seconds_mean")), fmt(cpu.get("fps"), 1)])
    return table(["Method", "Seconds/image (GPU)", "FPS (GPU)", "Seconds/image (CPU)",
                  "FPS (CPU)"], out)


def shop_table():
    rows = read_csv("shop_retrieval.csv")
    out = []
    for r in rows:
        label = r["features"].replace("shape", "shape (" + r.get("encoder", "hog").upper() + ")")
        if r["features"] == "colour + shape":
            label = f"**{label} (ours)**"
        out.append([label, fmt(r["type_p@k"]), fmt(r["colour_p@k"]), fmt(r["type_and_colour_p@k"])])
    return table(["Features", "Type P@5", "Colour P@5", "Type and colour P@5"], out)


TABLES = {"seg": seg_table, "pk": pk_table, "classifier": classifier_table, "speed": speed_table,
          "shop": shop_table}


def fill(text):
    def sub(m):
        return f"<!-- auto:{m.group(1)} -->\n{TABLES[m.group(1)]()}\n<!-- /auto -->"
    return re.sub(r"<!-- auto:(\w+) -->.*?<!-- /auto -->", sub, text, flags=re.S)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--print", action="store_true")
    args = parser.parse_args()
    if args.print:
        for name, f in TABLES.items():
            print(f"## {name}\n{f()}\n")
        return
    REPORT.write_text(fill(REPORT.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"Updated tables in {REPORT}")


if __name__ == "__main__":
    main()
