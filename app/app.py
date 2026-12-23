"""Gradio demo for Libaas Vision (outfit decomposer).

Run from the repo root:
    python -m app.app            # local
    python -m app.app --share    # public link (e.g. from Colab)

Privacy: webcam frames are processed in memory and never written to disk by this app;
Gradio's own temporary cache is cleared every few minutes (delete_cache below).
"""

import argparse
import html

import cv2
import gradio as gr

from src.classes import CLASSES, display_name
from src.config import load_config
from src.harmony import outfit_harmony, suggest_colours
from src.output import catalogue_entry, garment_crops, legend
from src.pipeline import Models, run_pipeline
from src.privacy import blur_faces  # noqa: F401  (also used by tests as app.blur_faces)
from src.recolor import recolor
from src import shop

CFG = load_config()
MODELS = Models(CFG)


def model_code():
    """Our U-Net (code "B") once its weights exist. Until then the demo falls back to the
    classical pipeline (code "A") so it still runs, and says so."""
    from pathlib import Path
    return "B" if Path(CFG["models"]["unet_weights"]).exists() else "A"


def to_bgr(image_rgb):
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)


def to_rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _thumb(image_bgr, height=120):
    """Small inline JPEG (base64) for an HTML card."""
    import base64
    h, w = image_bgr.shape[:2]
    small = cv2.resize(image_bgr, (max(1, int(w * height / h)), height), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def _bar(label, conf):
    pct = max(0, min(100, round(conf * 100)))
    return (f'<div class="lv-bar"><span>{html.escape(label)}</span>'
            f'<div class="lv-bar-track"><div class="lv-bar-fill" style="width:{pct}%"></div></div>'
            f'<b>{pct}%</b></div>')


def swatches_html(record, crops=None):
    """One card per garment: crop thumbnail, name, colour swatches, type and pattern."""
    if not record["garments"]:
        return "<div class='lv-empty'>No garments found. Try a full-body photo in good light.</div>"
    crops = crops or {}
    cards = []
    for g in record["garments"]:
        chips = "".join(
            f'<span class="lv-swatch" title="{html.escape(c["hex"])}">'
            f'<i style="background:{c["hex"]}"></i>{html.escape(c["name"])} '
            f'<small>{round(c["share"] * 100)}%</small></span>'
            for c in g.get("colours", []))
        details = ""
        if g.get("type"):
            details = _bar(g["type"], g["type_conf"]) + _bar(g["pattern"], g["pattern_conf"])
        thumb = (f'<img src="{_thumb(crops[g["garment"]])}" alt="{html.escape(g.get("label", g["garment"]))}">'
                 if g["garment"] in crops else "")
        cards.append(f'<div class="lv-card">{thumb}<div class="lv-card-body">'
                     f'<div class="lv-card-title">{html.escape(g.get("label", g["garment"]))}</div>'
                     f'<div>{chips}</div>{details}</div></div>')
    return '<div class="lv-cards">' + "".join(cards) + "</div>"


def describe_outfit(record):
    """A spoken-style sentence for screen readers and the read-aloud button."""
    garments = record.get("garments", [])
    if not garments:
        return "I could not find any clothes in this photo."
    from src.garment_classifier import TYPE_STYLE
    style = record.get("style")
    parts = []
    for g in garments:
        colour = g["colours"][0]["name"].lower() if g.get("colours") else ""
        kind = g.get("type") or g.get("label", g["garment"])
        # in an eastern outfit, a "shirt" or "shorts" guess for one crop reads wrong:
        # say kameez / shalwar / dupatta instead
        if style == "Eastern" and TYPE_STYLE.get(kind) == "Western":
            kind = g.get("label", g["garment"])
        pattern = g.get("pattern") if g.get("pattern") not in (None, "solid") else ""
        parts.append(" ".join(x for x in (colour, pattern, kind) if x))
    listing = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    head = {"Eastern": "This is an eastern outfit", "Western": "This is a western outfit",
            "Fusion": "This is a fusion outfit"}.get(style, "This outfit has")
    res = outfit_harmony(main_colours(record))
    tail = ""
    if res["score"] is not None:
        tail = (" The colours go well together." if res["score"] >= 75 else
                " The colours work, with some contrast." if res["score"] >= 50 else
                f" {res['verdict']}")
    return f"{head}: {listing}.{tail}"


def summary_html(record, seconds=None):
    style = record.get("style") or "Not sure"
    n = sum(g["garment"] != "footwear" for g in record.get("garments", []))
    res = outfit_harmony(main_colours(record))
    harmony = f"{res['score']}/100" if res["score"] is not None else "n/a"
    stats = [("Style", style), ("Pieces", str(n)), ("Colour harmony", harmony)]
    if seconds is not None:
        stats.append(("Time", f"{seconds:.1f} s"))
    return '<div class="lv-stats">' + "".join(
        f'<div class="lv-stat"><small>{k}</small><b>{html.escape(v)}</b></div>' for k, v in stats) + "</div>"


def main_colours(record):
    """{garment label: main colour name} from an outfit record."""
    return {g.get("label", g["garment"]): g["colours"][0]["name"]
            for g in record["garments"] if g.get("colours")}


def harmony_html(record):
    """Explainable colour-harmony score, plus colour suggestions for a missing or weak piece."""
    colours = main_colours(record)
    res = outfit_harmony(colours)
    if res["score"] is None:
        return "<p>Colour harmony needs at least two garments.</p>"
    rows = "".join(
        f"<li>{html.escape(p['a'])} + {html.escape(p['b'])}: <b>{p['rule']}</b> "
        f"({p['score']}) &ndash; {html.escape(p['why'])}</li>" for p in res["pairs"])
    present = {g["garment"] for g in record["garments"]}
    style = record.get("style")
    target_key = "dupatta" if "dupatta" not in present and "dress" not in present else None
    if target_key:
        target = display_name("dupatta", style)
        others = colours
    else:   # suggest a replacement for the piece in the weakest pair
        worst = min(res["pairs"], key=lambda p: p["score"])
        target = worst["b"]
        others = {k: v for k, v in colours.items() if k != target}
    sugg = suggest_colours({**others, target: None}, target, top=5)
    chips = "".join(
        f'<span title="{html.escape(why)}" style="display:inline-flex;align-items:center;'
        f'margin:2px 10px 2px 0"><span style="width:20px;height:20px;border-radius:4px;'
        f'border:1px solid #888;background:#%02x%02x%02x;margin-right:5px"></span>'
        f'{html.escape(name)} ({score})</span>' % shop_rgb(name)
        for name, score, why in sugg)
    reason = html.escape(sugg[0][2]) if sugg else ""
    return (f"<p><b>Colour harmony: {res['score']}/100</b> &ndash; {html.escape(res['verdict'])}</p>"
            f"<ul style='margin:4px 0 8px 18px'>{rows}</ul>"
            f"<p><b>Suggested {html.escape(target)} colours</b> (hover for why):</p>{chips}"
            f"<p style='color:#666;font-size:0.9em'>Top pick: {reason}</p>")


def shop_rgb(name):
    from src.harmony import colour_rgb
    return colour_rgb(name)


_SHOP = {}


def shop_index():
    """Load the product index once (built by `python -m src.shop build`)."""
    if "index" not in _SHOP:
        path = shop.default_index_path(CFG)
        if not path.exists():
            raise gr.Error("Product index not found: run `python -m src.shop build` first.")
        _SHOP["index"] = shop.load_index(path)
        cnn = MODELS.cnn if _SHOP["index"]["encoder"] == "cnn" else None
        _SHOP["encoder"] = shop.ShapeEncoder(cnn)
    return _SHOP["index"], _SHOP["encoder"]


def garment_choices(record):
    return [(g.get("label", g["garment"]), g["garment"]) for g in record["garments"]]


def studio_recolor(state, garment, colour, strength):
    """Recolour one garment of the last decomposed photo, keeping its texture."""
    if not state:
        raise gr.Error("Decompose a photo first.")
    if not garment:
        raise gr.Error("Choose a garment.")
    mask = state["index"] == CLASSES.index(garment)
    out = recolor(state["image"], mask, colour, lightness=strength)
    return to_rgb(out)


def studio_shop(state, garment):
    """Similar catalogue products for one garment of the last photo."""
    if not state:
        raise gr.Error("Decompose a photo first.")
    if not garment:
        raise gr.Error("Choose a garment.")
    crops = garment_crops(state["image"], state["index"], CLASSES)
    if garment not in crops:
        raise gr.Error("That garment was not found in the photo.")
    index, encoder = shop_index()
    results = shop.search(index, crops[garment][0], encoder, garment=garment, k=8)
    return [(to_rgb(cv2.imread(r[3])), f"{r[5]} ({r[0]:.2f})") for r in results]


def process(image_rgb, blur=True, show_gradcam=False, approach=None):
    """Gradio callback. Returns overlay, crops, Grad-CAM heatmaps, garment cards, catalogue
    entry, JSON, colour-harmony HTML, the studio state, the studio garment choices (twice),
    the summary strip and a spoken description."""
    if image_rgb is None:
        raise gr.Error("Upload a photo or take one with the webcam first.")
    image = to_bgr(image_rgb)
    if blur:
        image = blur_faces(image)
    import time
    t0 = time.time()
    try:
        result = run_pipeline(image, approach or model_code(), models=MODELS,
                              with_gradcam=show_gradcam)
    except (FileNotFoundError, RuntimeError) as e:   # untrained student / teacher without GPU
        raise gr.Error(str(e))
    labels = {g["garment"]: g.get("label", g["garment"]) for g in result["record"]["garments"]}
    crops = [(to_rgb(c), labels.get(g, g)) for g, c in result["crops"].items()]
    heatmaps = [(to_rgb(h), labels.get(g, g)) for g, h in result["heatmaps"].items()]
    record = result["record"]
    state = {"image": result["image"], "index": result["index"]}
    choices = garment_choices(record)
    seconds = time.time() - t0
    return (to_rgb(result["overlay"]), crops, heatmaps, swatches_html(record, result["crops"]),
            catalogue_entry(record), record, harmony_html(record), state,
            gr.update(choices=choices, value=choices[0][1] if choices else None),
            gr.update(choices=choices, value=choices[0][1] if choices else None),
            summary_html(record, seconds), describe_outfit(record))


DEMO_IMAGES = [("pk", "pk_00051.jpg"), ("pk", "pk_00616.jpg"), ("pk", "pk_00892.jpg"),
               ("pk", "pk_00747.jpg"), ("atr", "atr_00489.jpg"), ("atr", "atr_02250.jpg"),
               ("atr", "atr_01479.jpg")]


def demo_examples():
    """Local test photos (never used in training) for one-click demos. Not shipped in git:
    the photos belong to their brands / the ATR research dataset."""
    from pathlib import Path
    out = []
    for key, name in DEMO_IMAGES:
        path = Path(CFG["paths"][key]) / "images" / name
        if path.exists():
            out.append([str(path)])
    return out


def legend_html():
    from src.output import CLASS_COLOURS
    names = {"upper": "Upper · kameez, shirt", "lower": "Lower · shalwar, trousers",
             "dress": "Dress · frock, maxi", "dupatta": "Dupatta · scarf, shawl",
             "footwear": "Footwear"}
    chips = "".join(
        f'<span class="lv-legend"><i style="background:rgb{tuple(CLASS_COLOURS[c][::-1])}"></i>'
        f'{label}</span>' for c, label in names.items() if c in CLASS_COLOURS)
    return f'<div class="lv-legends">{chips}</div>'


CSS = """
:root, .dark {--lv-maroon:#6d1b3b; --lv-wine:#b8436f; --lv-gold:#c9973b;
       --lv-ink:var(--body-text-color); --lv-soft:var(--background-fill-secondary);
       --lv-line:var(--border-color-primary); --lv-card:var(--block-background-fill);}
.gradio-container {max-width: 1280px !important; margin: 0 auto !important;}
footer {display: none !important;}
.lv-nav {display:flex; align-items:center; justify-content:space-between; padding:10px 4px 14px;}
.lv-brand {display:flex; align-items:center; gap:12px;}
.lv-logo {width:42px; height:42px; border-radius:12px; display:grid; place-items:center;
          background:linear-gradient(135deg,var(--lv-maroon),var(--lv-gold)); color:#fff;
          font-weight:700; letter-spacing:.5px;}
.lv-brand b {font-size:20px; color:var(--lv-ink);} .lv-brand small {display:block; opacity:.65;}
.lv-badges span {font-size:12px; padding:5px 10px; border:1px solid var(--lv-line);
                 border-radius:999px; margin-left:6px; background:var(--lv-card); color:var(--lv-ink);}
.lv-hero {border-radius:18px; padding:30px 34px; color:#fff; margin-bottom:6px;
          background:radial-gradient(1200px 300px at 85% -40%, rgba(201,151,59,.55), transparent),
                     linear-gradient(120deg,#4a1029 0%,#6d1b3b 45%,#8e2c57 100%);}
.lv-hero h1 {margin:0 0 8px; font-size:34px; line-height:1.15; color:#fff;}
.lv-hero p {margin:0; font-size:16px; opacity:.92; max-width:760px;}
.lv-hero, .lv-hero * {color:#fff !important;}
.lv-hero-stats {display:flex; gap:12px; flex-wrap:wrap; margin-top:18px;}
.lv-hero-stats div {background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.18);
                    border-radius:12px; padding:10px 14px; min-width:150px;}
.lv-hero-stats b {display:block; font-size:20px;} .lv-hero-stats small {opacity:.85;}
.lv-section-title {font-size:13px; text-transform:uppercase; letter-spacing:1.2px;
                   color:var(--lv-wine); font-weight:700; margin:4px 0 6px;}
.lv-legends {display:flex; flex-wrap:wrap; gap:6px 14px; font-size:13px; padding:4px 2px;}
.lv-legend i, .lv-swatch i {display:inline-block; width:14px; height:14px; border-radius:4px;
                            margin-right:6px; vertical-align:-2px; border:1px solid rgba(0,0,0,.15);}
.lv-stats {display:grid; grid-template-columns:repeat(auto-fit,minmax(120px,1fr)); gap:10px;}
.lv-stat {background:var(--lv-soft); border:1px solid var(--lv-line); border-radius:12px;
          padding:10px 12px;}
.lv-stat small {display:block; opacity:.65; font-size:12px;} .lv-stat b {font-size:18px; color:var(--lv-ink);}
.lv-cards {display:grid; grid-template-columns:repeat(auto-fill,minmax(250px,1fr)); gap:12px;}
.lv-card {display:flex; gap:12px; background:var(--lv-card); border:1px solid var(--lv-line);
          border-radius:14px; padding:10px; box-shadow:0 1px 2px rgba(0,0,0,.04);}
.lv-card img {height:120px; width:auto; max-width:96px; object-fit:cover; border-radius:10px;}
.lv-card-body {flex:1; min-width:0;}
.lv-card-title {font-weight:700; text-transform:capitalize; margin-bottom:6px; color:var(--lv-ink);}
.lv-swatch {display:inline-flex; align-items:center; font-size:12.5px; margin:0 10px 4px 0;}
.lv-swatch small {opacity:.6; margin-left:3px;}
.lv-bar {display:grid; grid-template-columns:78px 1fr 38px; align-items:center; gap:6px;
         font-size:12px; margin-top:5px; text-transform:capitalize;}
.lv-bar-track {height:6px; background:var(--lv-soft); border-radius:999px; overflow:hidden;}
.lv-bar-fill {height:100%; background:linear-gradient(90deg,var(--lv-wine),var(--lv-gold));}
.lv-empty {padding:18px; border:1px dashed var(--lv-line); border-radius:12px; opacity:.75;}
.lv-uses {display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:14px;}
.lv-use {background:var(--lv-card); border:1px solid var(--lv-line); border-radius:16px; padding:18px;}
.lv-use .ic {font-size:26px;} .lv-use h3 {margin:6px 0 4px; color:var(--lv-ink);}
.lv-use p {margin:0 0 8px; font-size:14px; opacity:.85;}
.lv-use ul {margin:0 0 0 18px; font-size:13.5px;} .lv-use .try {margin-top:10px; font-size:12.5px;
          color:var(--lv-wine); font-weight:600;}
.lv-footer {text-align:center; font-size:12.5px; opacity:.7; padding:18px 0 6px;}
.lv-note {font-size:13px; opacity:.75;}
"""

USE_CASES = [
    ("🛍️", "Online stores and brands",
     "Every new product photo needs a title, type, colours and tags. Typing them by hand is slow "
     "and inconsistent.",
     ["Upload the model shot: get each garment cut out with its type, pattern and colours",
      "Copy the ready-made catalogue line straight into the listing",
      "Works for kameez-shalwar-dupatta sets as well as western wear"],
     "Try it: Analyse tab, then copy the catalogue entry"),
    ("👁️", "Visually impaired people",
     "Choosing clothes that match is hard when you cannot see the colours.",
     ["Point the webcam at the outfit and press Read aloud",
      'Hears each piece and its colour, e.g. "maroon printed kurta, cream shalwar"',
      "Tells whether the colours go together, and what colour would fit better"],
     "Try it: Analyse tab, webcam, then Read aloud"),
    ("🔎", "Shoppers: shop the look",
     "You saw an outfit you like but do not know what to search for.",
     ["Upload the photo, pick a garment",
      "See the most similar products by colour and shape",
      "Each match is explained (same type, close colour)"],
     "Try it: Style Studio, Shop the look"),
    ("🧵", "Tailors and boutiques",
     "Customers want to see a design in another colour before fabric is dyed or stitched.",
     ["Recolour the kameez, shalwar or dupatta in one click",
      "The print, folds and texture stay real",
      "Colour-harmony score helps pick a combination"],
     "Try it: Style Studio, Try another colour"),
    ("👗", "Wardrobe and styling apps",
     "A digital wardrobe needs each garment separated and described before it can recommend "
     "outfits.",
     ["Turns one full-outfit photo into separate, tagged garments",
      "Explainable colour rules (complementary, analogous...) instead of a black box",
      "The building block of our FYP: an interpretable outfit recommender"],
     "Try it: the outfit record (JSON) is ready for an app"),
    ("📊", "Fashion research and trends",
     "Brands and researchers want to know which colours and styles are worn, eastern vs western.",
     ["Run it over many photos: colours, garment types and style per photo",
      "Compare seasons, cities or collections",
      "Runs on an ordinary laptop, about half a second per photo"],
     "Try it: the JSON output, one record per photo"),
]


def uses_html():
    cards = "".join(
        f'<div class="lv-use"><div class="ic">{ic}</div><h3>{html.escape(title)}</h3>'
        f'<p>{html.escape(problem)}</p><ul>{"".join(f"<li>{html.escape(x)}</li>" for x in how)}</ul>'
        f'<div class="try">{html.escape(try_it)}</div></div>'
        for ic, title, problem, how, try_it in USE_CASES)
    return ('<div class="lv-section-title">Who it helps</div>'
            '<p style="margin:0 0 14px">Libaas Vision turns one photo of a person into separate, '
            'described garments. That one ability solves real problems:</p>'
            f'<div class="lv-uses">{cards}</div>')


def header_html():
    return ('<div class="lv-nav"><div class="lv-brand"><div class="lv-logo">LV</div>'
            '<div><b>Libaas Vision</b><small>Outfit understanding for eastern and western wear</small>'
            '</div></div><div class="lv-badges"><span>Runs on a laptop</span>'
            '<span>Faces blurred</span><span>Own AI, trained from scratch</span></div></div>'
            '<div class="lv-hero"><h1>See every garment in an outfit, in half a second.</h1>'
            '<p>Upload a photo or use your webcam. Libaas Vision finds the kameez, shalwar, dupatta, '
            'shirt, trousers, dress and shoes, then tells you their colours, type, pattern and '
            'whether the outfit works together.</p>'
            '<div class="lv-hero-stats">'
            '<div><b>6</b><small>garment classes</small></div>'
            '<div><b>Eastern + Western</b><small>outfit styles</small></div>'
            '<div><b>~0.5 s</b><small>per photo on a laptop</small></div>'
            '<div><b>87.9%</b><small>garment-type accuracy</small></div>'
            '</div></div>')


def model_note():
    if model_code() == "B":
        return "Model: our U-Net, trained from scratch."
    return ("Our U-Net weights are not on this machine yet, so the classical fallback is "
            "running. Put `unet_scratch.pt` in the weights folder to use our model.")


def model_status_html():
    """What is trained on this machine, for the 'How it works' tab."""
    from pathlib import Path
    rows = []
    for label, path, how in [
        ("Garment segmentation (our U-Net)", CFG["models"]["unet_weights"], "train on Kaggle"),
        ("Garment type and pattern (our CNN)", CFG["models"]["classifier_weights"],
         "python -m src.train_classifier"),
        ("Shop-the-look index", str(shop.default_index_path(CFG)), "python -m src.shop build"),
    ]:
        ok = Path(path).exists()
        state = "ready" if ok else f"missing ({how})"
        colour = "#2e7d32" if ok else "#b26a00"
        rows.append(f"<tr><td>{label}</td><td style='color:{colour}'><b>{state}</b></td></tr>")
    return "<table style='width:100%'>" + "".join(rows) + "</table>"


HOW_IT_WORKS = """
### From photo to answer
**photo → clean-up → our U-Net → tidy masks → colours, type, style → cards, catalogue line, JSON**

1. **Prepare the photo**: resize, bilateral filter (removes noise, keeps edges), CLAHE on the LAB
   lightness channel (evens out lighting), find the person.
2. **Find the garments, our model**: a U-Net trained **from random weights** labels every pixel as
   one of 6 classes. It looks at the photo and its mirror image and averages both.
3. **Tidy the masks**: remove small blobs, fill holes, resolve overlaps, smooth edges.
4. **Describe each piece**: dominant colours by k-means in LAB, named; garment type and pattern by
   **our own CNN** (also trained from scratch); Grad-CAM shows where the CNN looked.
5. **Style Studio**: recolour a garment with its texture kept, an explainable colour-harmony
   score, and similar products from a catalogue.

### Classes
| Class | Eastern | Western |
|---|---|---|
| upper | kameez, kurta | shirt, top, t-shirt, jacket |
| lower | shalwar, churidar | trousers, jeans, skirt, shorts |
| dress | frock, maxi | dress |
| dupatta | dupatta, shawl | scarf, stole |
| footwear | khussa, sandals | shoes, heels |

### How it learned
- **Western clothes**: 17,706 street photos (ATR dataset) with human-drawn masks.
- **Pakistani clothes**: no public dataset has dupattas, so a large vision-language model
  (Qwen3-VL) and SAM acted as a **teacher** and labelled Pakistani brand photos. Our small model
  learned from those labels; the teacher is not part of the app.
- **Garment types**: our CNN learned 19 types and 5 patterns from 44,000 product photos.

**Privacy**: faces are blurred by default; webcam frames are processed in memory and never saved.
"""

SPEAK_JS = """(text) => {
  if (!text) { return; }
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.rate = 0.95;
  window.speechSynthesis.speak(u);
}"""


def build_ui():
    with gr.Blocks(title="Libaas Vision", delete_cache=(300, 300)) as demo:
        gr.HTML(header_html())
        state = gr.State(None)
        with gr.Tabs():
            with gr.Tab("Analyse an outfit"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        gr.HTML('<div class="lv-section-title">1 · Your photo</div>')
                        image = gr.Image(sources=["upload", "webcam"], type="numpy",
                                         show_label=False, height=440)
                        with gr.Row():
                            blur = gr.Checkbox(value=True, label="Blur faces")
                            gradcam = gr.Checkbox(value=False, label="Explain type (Grad-CAM)")
                        run = gr.Button("Analyse outfit", variant="primary", size="lg")
                        examples = demo_examples()
                        if examples:
                            gr.Examples(examples, inputs=[image],
                                        label="Or try a photo the model never saw in training",
                                        examples_per_page=8)
                        gr.Markdown(model_note(), elem_classes="lv-note")
                    with gr.Column(scale=7):
                        gr.HTML('<div class="lv-section-title">2 · What we found</div>')
                        summary = gr.HTML('<div class="lv-empty">Results appear here.</div>')
                        overlay = gr.Image(type="numpy", show_label=False, format="png",
                                           height=440)
                        gr.HTML(legend_html())
                gr.HTML('<div class="lv-section-title">3 · Each garment</div>')
                swatches = gr.HTML()
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        description = gr.Textbox(label="Description (for screen readers)",
                                                 lines=2, interactive=False)
                        speak = gr.Button("🔊 Read aloud", size="sm")
                    with gr.Column(scale=4):
                        catalogue = gr.Textbox(label="Catalogue entry (copy into a listing)",
                                               lines=2, interactive=False, buttons=["copy"])
                with gr.Accordion("Details: crops, Grad-CAM and the outfit record (JSON)",
                                  open=False):
                    with gr.Row():
                        crops = gr.Gallery(label="Garment crops", columns=5, height=220)
                        heatmaps = gr.Gallery(label="Grad-CAM: where the CNN looked",
                                              columns=5, height=220)
                    record = gr.JSON(show_label=False)
            with gr.Tab("Style Studio"):
                gr.Markdown("Analyse a photo first, then try colours and find similar products.")
                with gr.Row(equal_height=False):
                    with gr.Column():
                        gr.HTML('<div class="lv-section-title">Colour harmony</div>')
                        harmony = gr.HTML("<div class='lv-empty'>No outfit yet.</div>")
                    with gr.Column():
                        gr.HTML('<div class="lv-section-title">Try another colour</div>')
                        rc_garment = gr.Dropdown(label="Garment", choices=[])
                        with gr.Row():
                            rc_colour = gr.ColorPicker(value="#1f3a93", label="New colour")
                            rc_strength = gr.Slider(0, 1, value=0.7, step=0.05,
                                                    label="Match brightness")
                        rc_button = gr.Button("Recolour", variant="primary")
                        rc_out = gr.Image(type="numpy", show_label=False, format="png",
                                          height=380)
                gr.HTML('<div class="lv-section-title">Shop the look</div>')
                with gr.Row():
                    sh_garment = gr.Dropdown(label="Garment", choices=[], scale=3)
                    sh_button = gr.Button("Find similar products", variant="primary", scale=1)
                sh_out = gr.Gallery(show_label=False, columns=8, height=240)
            with gr.Tab("Who it helps"):
                gr.HTML(uses_html())
            with gr.Tab("How it works"):
                gr.HTML('<div class="lv-section-title">Ready on this machine</div>')
                gr.HTML(model_status_html())
                gr.Markdown(HOW_IT_WORKS)
        gr.HTML('<div class="lv-footer">Libaas Vision · AIL-304 Computer Vision Lab · '
                'Iman Imran, Syeda Rimsha Ahmed Zaidi, Alishba Tahir · '
                'photos stay on this computer</div>')
        run.click(process, inputs=[image, blur, gradcam],
                  outputs=[overlay, crops, heatmaps, swatches, catalogue, record, harmony,
                           state, rc_garment, sh_garment, summary, description])
        speak.click(None, inputs=[description], js=SPEAK_JS)
        rc_button.click(studio_recolor, inputs=[state, rc_garment, rc_colour, rc_strength],
                        outputs=rc_out)
        sh_button.click(studio_shop, inputs=[state, sh_garment], outputs=sh_out)
    return demo


THEME = gr.themes.Soft(primary_hue="rose", secondary_hue="amber", neutral_hue="stone",
                       radius_size="lg")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open", action="store_true", help="open the browser automatically")
    args = parser.parse_args()
    build_ui().launch(share=args.share, server_port=args.port, css=CSS, inbrowser=args.open,
                      theme=THEME)


if __name__ == "__main__":
    main()
