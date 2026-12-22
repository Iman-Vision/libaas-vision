"""Gradio demo for the Pakistani Outfit Decomposer.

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
from src.recolor import recolor
from src import shop

CFG = load_config()
MODELS = Models(CFG)


def model_code():
    """Our U-Net (code "B") once its weights exist. Until then the demo falls back to the
    classical pipeline (code "A") so it still runs, and says so."""
    from pathlib import Path
    return "B" if Path(CFG["models"]["unet_weights"]).exists() else "A"


def model_note():
    if model_code() == "B":
        return "Model: our U-Net, trained from scratch."
    return ("Our U-Net weights are not on this machine yet, so the classical fallback is "
            "running. Put `unet_scratch.pt` in the weights folder to use our model.")


def to_bgr(image_rgb):
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)


def to_rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


_FACES = None


def blur_faces(image_bgr):
    """Blur detected faces (OpenCV Haar cascade) before anything else sees the image."""
    global _FACES
    if _FACES is None:
        _FACES = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    out = image_bgr.copy()
    min_side = max(24, min(gray.shape) // 20)
    for (x, y, w, h) in _FACES.detectMultiScale(gray, 1.1, 5, minSize=(min_side, min_side)):
        pad = int(0.15 * w)
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(out.shape[1], x + w + pad), min(out.shape[0], y + h + pad)
        k = max(15, (w // 2) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), 0)
    return out


def swatches_html(record):
    """Colour swatches per garment, with type/pattern when the classifier is loaded."""
    if not record["garments"]:
        return "<p>No garments found.</p>"
    rows = []
    for g in record["garments"]:
        chips = "".join(
            f'<span style="display:inline-flex;align-items:center;margin:2px 10px 2px 0">'
            f'<span style="width:22px;height:22px;border-radius:4px;border:1px solid #888;'
            f'background:{c["hex"]};margin-right:6px"></span>'
            f'{html.escape(c["name"])} ({round(c["share"] * 100)}%)</span>'
            for c in g.get("colours", []))
        extra = ""
        if g.get("type"):
            extra = (f' &middot; {html.escape(g["type"])} ({g["type_conf"]:.0%}), '
                     f'{html.escape(g["pattern"])} ({g["pattern_conf"]:.0%})')
        rows.append(f'<div style="margin-bottom:8px"><b>{html.escape(g.get("label", g["garment"]))}</b>'
                    f'{extra}<div>{chips}</div></div>')
    style = record.get("style") or "not sure"
    return f'<p><b>Outfit style:</b> {html.escape(style)}</p>' + "".join(rows)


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
    """Gradio callback. Returns overlay, crops, Grad-CAM heatmaps, swatches, catalogue entry,
    JSON, colour-harmony HTML, the studio state and the studio garment choices."""
    if image_rgb is None:
        raise gr.Error("Upload a photo or take one with the webcam first.")
    image = to_bgr(image_rgb)
    if blur:
        image = blur_faces(image)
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
    return (to_rgb(result["overlay"]), crops, heatmaps, swatches_html(record),
            catalogue_entry(record), record, harmony_html(record), state,
            gr.update(choices=choices, value=choices[0][1] if choices else None),
            gr.update(choices=choices, value=choices[0][1] if choices else None))


DEMO_IMAGES = ["atr_00432.jpg", "atr_01587.jpg", "atr_00584.jpg", "atr_00201.jpg"]


def demo_examples():
    """A few local ATR test photos for one-click demos (not shipped in git: research licence)."""
    from pathlib import Path
    folder = Path(CFG["paths"]["atr"]) / "images"
    return [[str(folder / n)] for n in DEMO_IMAGES if (folder / n).exists()]


def build_ui():
    with gr.Blocks(title="Pakistani Outfit Decomposer", delete_cache=(300, 300)) as demo:
        gr.Markdown("# Pakistani Outfit Decomposer\n"
                    "Splits an outfit photo, eastern or western, into **upper, lower, dress, dupatta/scarf and footwear**, with colours, type and style.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(sources=["upload", "webcam"], type="numpy", label="Outfit photo")
                gr.Markdown(model_note())
                with gr.Row():
                    blur = gr.Checkbox(value=True, label="Blur faces")
                    gradcam = gr.Checkbox(value=False, label="Grad-CAM (needs classifier)")
                run = gr.Button("Decompose", variant="primary")
                examples = demo_examples()
                if examples:
                    gr.Examples(examples, inputs=[image], label="Try an example")
                gr.Image(to_rgb(legend(CFG["classes"])), label="Legend", interactive=False,
                         height=130)
            with gr.Column():
                overlay = gr.Image(type="numpy", label="Garment masks", format="png")
                catalogue = gr.Textbox(label="Catalogue entry (ready for a product listing)",
                                       lines=3, interactive=False)
                swatches = gr.HTML(label="Colours and type")
        with gr.Row():
            crops = gr.Gallery(label="Garment crops", columns=4, height=260)
            heatmaps = gr.Gallery(label="Grad-CAM", columns=4, height=260)
        state = gr.State(None)
        gr.Markdown("## Style Studio\nWhat a shop or a shopper can do once the outfit is decomposed.")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Colour harmony")
                harmony = gr.HTML()
            with gr.Column():
                gr.Markdown("### Try another colour (texture kept)")
                rc_garment = gr.Dropdown(label="Garment", choices=[])
                with gr.Row():
                    rc_colour = gr.ColorPicker(value="#1f3a93", label="New colour")
                    rc_strength = gr.Slider(0, 1, value=0.7, step=0.05,
                                            label="Match brightness of new colour")
                rc_button = gr.Button("Recolour")
                rc_out = gr.Image(type="numpy", label="Recoloured", format="png")
        gr.Markdown("### Shop the look: similar catalogue products")
        with gr.Row():
            sh_garment = gr.Dropdown(label="Garment", choices=[], scale=1)
            sh_button = gr.Button("Find similar", scale=1)
        sh_out = gr.Gallery(label="Similar products", columns=8, height=220)
        record = gr.JSON(label="Outfit record (JSON)")
        run.click(process, inputs=[image, blur, gradcam],
                  outputs=[overlay, crops, heatmaps, swatches, catalogue, record, harmony,
                           state, rc_garment, sh_garment])
        rc_button.click(studio_recolor, inputs=[state, rc_garment, rc_colour, rc_strength],
                        outputs=rc_out)
        sh_button.click(studio_shop, inputs=[state, sh_garment], outputs=sh_out)
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_ui().launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
