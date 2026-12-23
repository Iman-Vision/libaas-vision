"""Figures for the report, written to results/figures/ (PNG, light background).

    python -m src.make_figures

Each figure is made only when its data exists, so this can run at any stage:
  pipeline.png        the system at a glance (always)
  qualitative.png     photo | ground truth | classical baseline | our U-Net, on ATR test photos
  iou_per_class.png   IoU per garment class for each method (results/segmentation_atr.csv)
  training_curve.png  our U-Net's validation mIoU per epoch (results/unet_history.csv)
  retrieval.png       shop-the-look precision@5: colour vs shape vs both (results/shop_retrieval.csv)
"""

import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from src.config import REPO_ROOT, load_config  # noqa: E402

OUT = REPO_ROOT / "results" / "figures"
RESULTS = REPO_ROOT / "results"
# validated categorical slots 1-3 (blue, orange, aqua); at most three series per chart
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
GARMENTS = ["upper", "lower", "dress", "dupatta", "footwear"]
METHODS = [("A", "Classical baseline"), ("B", "Our U-Net (scratch)"), ("C", "VLM teacher")]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 160, "savefig.bbox": "tight"})


def read_csv(name):
    path = RESULTS / name
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def grouped_bars(ax, groups, series, values, ylabel):
    """values[s][g]; thin bars with a 2px gap, value labels above each bar."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, name in enumerate(series):
        pos = x - 0.4 + width * (i + 0.5)
        vals = np.array(values[i])
        ax.bar(pos, np.nan_to_num(vals), width * 0.92, color=SERIES[i], label=name,
               edgecolor="white", linewidth=1)
        for p, v in zip(pos, vals):
            if not np.isnan(v):
                ax.text(p, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5,
                        color=TEXT2)
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if n >= 2:                      # one series needs no legend
        ax.legend(frameon=False, ncol=n, loc="upper center", bbox_to_anchor=(0.5, 1.13))


def fig_iou():
    """IoU per class on western (ATR) and Pakistani test photos, side by side."""
    def rows_of(name):
        return {r["approach"]: r for r in read_csv(name)}
    atr, atr_before = rows_of("segmentation_atr.csv"), rows_of("segmentation_atr_before_pk.csv")
    pk, pk_before = rows_of("segmentation_pk.csv"), rows_of("segmentation_pk_before.csv")
    if not atr:
        return None
    if atr_before:          # fine-tuned on Pakistani photos: show both U-Nets
        series = ["Classical baseline", "Our U-Net, ATR only", "Our U-Net, + Pakistani labels"]
        panels = [("Western test photos (ATR)", [atr.get("A", {}), atr_before.get("B", {}), atr.get("B", {})])]
        if pk:
            panels.append(("Pakistani test photos", [pk.get("A", {}), pk_before.get("B", {}), pk.get("B", {})]))
    else:
        present = [(c, n) for c, n in METHODS if c in atr]
        series = [n for _, n in present]
        panels = [("Western test photos (ATR)", [atr[c] for c, _ in present])]
        if pk and all(c in pk for c, _ in present):
            panels.append(("Pakistani test photos", [pk[c] for c, _ in present]))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2 * len(panels), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (title, rs) in zip(axes, panels):
        grouped_bars(ax, GARMENTS, series, [[num(r.get(f"iou_{g}")) for g in GARMENTS] for r in rs],
                     "IoU (higher is better)" if ax is axes[0] else "")
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left", fontsize=11, pad=30)
        if ax is not axes[0] and ax.get_legend():
            ax.get_legend().remove()
    fig.tight_layout()
    return fig


def fig_training():
    rows = read_csv("unet_history.csv")
    if not rows:
        return None
    ep = [int(r["epoch"]) for r in rows]
    val = [num(r["val_miou"]) for r in rows]
    tr = [num(r["train_miou"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    if rows[0].get("val_miou_atr") not in (None, ""):
        # one validation curve per group (western, Pakistani), plus their mean used for picking
        ax.plot(ep, [num(r["val_miou_atr"]) for r in rows], color=SERIES[2], linewidth=1.5)
        ax.plot(ep, [num(r["val_miou_pk"]) for r in rows], color=SERIES[2], linewidth=1.5,
                linestyle="--")
        ax.text(ep[-1] + 0.3, num(rows[-1]["val_miou_atr"]), "val western", va="center",
                fontsize=8.5, color=TEXT2)
        ax.text(ep[-1] + 0.3, num(rows[-1]["val_miou_pk"]), "val Pakistani", va="center",
                fontsize=8.5, color=TEXT2)
    ax.plot(ep, val, color=SERIES[0], linewidth=2, label="validation")
    ax.plot(ep, tr, color=SERIES[1], linewidth=2, label="training")
    best = int(np.nanargmax(val))
    ax.scatter([ep[best]], [val[best]], s=40, color=SERIES[0], edgecolor="white",
               linewidth=2, zorder=3)
    ax.annotate(f"best {val[best]:.3f} (epoch {ep[best]})", (ep[best], val[best]),
                xytext=(6, -14), textcoords="offset points", fontsize=8.5, color=TEXT2)
    for y, name, c in ((val[-1], "validation", SERIES[0]), (tr[-1], "training", SERIES[1])):
        ax.text(ep[-1] + 0.3, y, name, va="center", fontsize=8.5, color=TEXT2)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("epoch")
    ax.set_ylabel("mIoU")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_xlim(min(ep), max(ep) + max(1.5, len(ep) / 8))
    ax.set_title("Our U-Net learning from random weights", loc="left", fontsize=11)
    return fig


def fig_retrieval():
    rows = read_csv("shop_retrieval.csv")
    if not rows:
        return None
    metrics = [("type_p@k", "right type"), ("colour_p@k", "right colour"),
               ("type_and_colour_p@k", "both")]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    grouped_bars(ax, [m for _, m in metrics], [r["features"] for r in rows][:3],
                 [[num(r[k]) for k, _ in metrics] for r in rows[:3]], "precision@5")
    ax.set_ylim(0, 1)
    ax.set_title("Shop the look: which features find similar products", loc="left",
                 fontsize=11, pad=28)
    return fig


def fig_pipeline():
    steps = [("Photo", "upload or\nwebcam"), ("Pre-process", "filter, CLAHE,\nperson box"),
             ("Our U-Net", "6 classes,\nfrom scratch"), ("Clean-up", "blobs, holes,\noverlaps"),
             ("Attributes", "colours, type,\nGrad-CAM"), ("Output", "overlay, crops\nJSON, catalogue"),
             ("Style Studio", "recolour, harmony\nshop the look")]
    fig, ax = plt.subplots(figsize=(12, 3.1))
    ax.set_xlim(0, len(steps) * 1.7)
    ax.set_ylim(-1.35, 1.25)
    ax.axis("off")
    for i, (title, sub) in enumerate(steps):
        x = i * 1.7 + 0.1
        main = title == "Our U-Net"
        ax.add_patch(FancyBboxPatch((x, -0.45), 1.4, 1.2, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=SERIES[0] if main else "#f4f6fa",
                                    edgecolor=SERIES[0], linewidth=1.5))
        c = "white" if main else TEXT
        ax.text(x + 0.7, 0.42, title, ha="center", va="center", fontsize=10.5, weight="bold", color=c)
        ax.text(x + 0.7, -0.08, sub, ha="center", va="center", fontsize=8, color=c if main else TEXT2)
        if i < len(steps) - 1:
            ax.annotate("", (x + 1.62, 0.15), (x + 1.42, 0.15),
                        arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.2))
    tx = 2 * 1.7 + 0.1
    ax.add_patch(FancyBboxPatch((tx - 1.7, -1.3), 1.9, 0.5, boxstyle="round,pad=0.02,rounding_size=0.1",
                                facecolor="#fff3ec", edgecolor=SERIES[1], linewidth=1.2))
    ax.text(tx - 0.75, -1.05, "VLM teacher\n(Qwen3-VL + SAM) labels", ha="center", va="center",
            fontsize=8, color=TEXT)
    ax.annotate("", (tx + 0.5, -0.47), (tx + 0.2, -0.9),
                arrowprops=dict(arrowstyle="-|>", color=SERIES[1], lw=1.2, linestyle="--"))
    ax.text(tx + 0.6, -0.78, "training labels", fontsize=7.5, color=TEXT2)
    return fig


def fig_qualitative(cfg, names=("atr_00432.jpg", "atr_01587.jpg", "atr_00657.jpg", "atr_00346.jpg")):
    from src.classes import CLASSES
    from src.output import overlay
    from src.pipeline import Models, run_pipeline
    from src.privacy import blur_faces
    atr = Path(cfg["paths"]["atr"])
    names = [n for n in names if (atr / "images" / n).exists()]
    if not names:
        return None
    models = Models(cfg)
    has_unet = Path(cfg["models"]["unet_weights"]).exists()
    cols = ["Photo", "Ground truth", "Classical baseline"] + (["Our U-Net"] if has_unet else [])
    fig, axes = plt.subplots(len(names), len(cols), figsize=(2.1 * len(cols), 3.0 * len(names)))
    axes = np.atleast_2d(axes)
    for r, n in enumerate(names):
        img = blur_faces(cv2.imread(str(atr / "images" / n)))     # no identifiable faces
        res_a = run_pipeline(img, "A", models=models, cfg=cfg, classify=False)
        base = res_a["image"]
        gt = cv2.resize(cv2.imread(str(atr / "masks" / n.replace(".jpg", ".png")), 0),
                        base.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        tiles = [base, overlay(base, gt, CLASSES), res_a["overlay"]]
        if has_unet:
            tiles.append(run_pipeline(img, "B", models=models, cfg=cfg, classify=False)["overlay"])
        for c, tile in enumerate(tiles):
            ax = axes[r, c]
            ax.imshow(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=10)
    from matplotlib.patches import Patch
    from src.output import CLASS_COLOURS
    handles = [Patch(color=np.array(CLASS_COLOURS[g][::-1]) / 255, label=g) for g in GARMENTS]
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.legend(handles=handles, ncol=5, frameon=False, loc="lower center", fontsize=9)
    return fig


def fig_pk_examples(cfg, n=4):
    """Pakistani test photos: photo | teacher label | U-Net ATR only | U-Net + Pakistani labels."""
    import copy
    from src.classes import CLASSES
    from src.output import overlay
    from src.pipeline import Models, run_pipeline
    from src.privacy import blur_faces
    pk = Path(cfg["paths"]["pk"])
    split = REPO_ROOT / cfg["paths"]["splits"] / "pk" / "test.txt"
    before_w = Path(cfg["models"]["unet_weights"]).with_name("unet_atr_only.pt")
    if not split.exists() or not before_w.exists() or not (pk / "images").exists():
        return None
    names = [x for x in split.read_text().split() if (pk / "images" / x).exists()]
    # prefer photos where the teacher found a dupatta (the class the story is about)
    with_dupatta = [x for x in names if (cv2.imread(str(pk / "masks" / x.replace(".jpg", ".png")), 0)
                                         == CLASSES.index("dupatta")).mean() > 0.03]
    names = (with_dupatta + names)[:n]
    cfg_before = copy.deepcopy(cfg)
    cfg_before["models"]["unet_weights"] = str(before_w)
    m_before, m_after = Models(cfg_before), Models(cfg)
    cols = ["Photo", "Teacher label", "U-Net, ATR only", "U-Net, + Pakistani labels"]
    fig, axes = plt.subplots(len(names), 4, figsize=(8.4, 3.0 * len(names)))
    axes = np.atleast_2d(axes)
    for r, x in enumerate(names):
        img = blur_faces(cv2.imread(str(pk / "images" / x)))
        a = run_pipeline(img, "B", models=m_after, cfg=cfg, classify=False)
        b = run_pipeline(img, "B", models=m_before, cfg=cfg_before, classify=False)
        base = a["image"]
        gt = cv2.resize(cv2.imread(str(pk / "masks" / x.replace(".jpg", ".png")), 0),
                        base.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        for c, tile in enumerate([base, overlay(base, gt, CLASSES), b["overlay"], a["overlay"]]):
            ax = axes[r, c]
            ax.imshow(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=9.5)
    from matplotlib.patches import Patch
    from src.output import CLASS_COLOURS
    handles = [Patch(color=np.array(CLASS_COLOURS[g][::-1]) / 255, label=g) for g in GARMENTS]
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.legend(handles=handles, ncol=5, frameon=False, loc="lower center", fontsize=9)
    return fig


def main():
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    for name, make in [("pipeline", fig_pipeline), ("iou_per_class", fig_iou),
                       ("training_curve", fig_training), ("retrieval", fig_retrieval),
                       ("qualitative", lambda: fig_qualitative(cfg)),
                       ("pk_examples", lambda: fig_pk_examples(cfg))]:
        fig = make()
        if fig is None:
            print(f"skip {name}: no data yet")
            continue
        fig.savefig(OUT / f"{name}.png", facecolor="white")
        plt.close(fig)
        made.append(name)
    print(f"Wrote {', '.join(made)} to {OUT}")


if __name__ == "__main__":
    main()
