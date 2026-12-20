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

from src.config import load_config
from src.output import catalogue_entry, legend
from src.pipeline import APPROACHES, Models, run_pipeline

CFG = load_config()
MODELS = Models(CFG)
APPROACH_CHOICES = [(f"{k}: {v}", k) for k, v in APPROACHES.items()]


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


def process(image_rgb, approach, blur=True, show_gradcam=False):
    """Gradio callback. Returns overlay, crops, Grad-CAM heatmaps, swatches, JSON."""
    if image_rgb is None:
        raise gr.Error("Upload a photo or take one with the webcam first.")
    image = to_bgr(image_rgb)
    if blur:
        image = blur_faces(image)
    try:
        result = run_pipeline(image, approach, models=MODELS, with_gradcam=show_gradcam)
    except (FileNotFoundError, RuntimeError) as e:   # untrained student / teacher without GPU
        raise gr.Error(str(e))
    labels = {g["garment"]: g.get("label", g["garment"]) for g in result["record"]["garments"]}
    crops = [(to_rgb(c), labels.get(g, g)) for g, c in result["crops"].items()]
    heatmaps = [(to_rgb(h), labels.get(g, g)) for g, h in result["heatmaps"].items()]
    return (to_rgb(result["overlay"]), crops, heatmaps, swatches_html(result["record"]),
            catalogue_entry(result["record"]), result["record"])


def build_ui():
    with gr.Blocks(title="Pakistani Outfit Decomposer", delete_cache=(300, 300)) as demo:
        gr.Markdown("# Pakistani Outfit Decomposer\n"
                    "Splits an outfit photo, eastern or western, into **upper, lower, dress, dupatta/scarf and footwear**, with colours, type and style.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(sources=["upload", "webcam"], type="numpy", label="Outfit photo")
                approach = gr.Radio(APPROACH_CHOICES, value="A", label="Segmentation approach")
                with gr.Row():
                    blur = gr.Checkbox(value=True, label="Blur faces")
                    gradcam = gr.Checkbox(value=False, label="Grad-CAM (needs classifier)")
                run = gr.Button("Decompose", variant="primary")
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
        record = gr.JSON(label="Outfit record (JSON)")
        run.click(process, inputs=[image, approach, blur, gradcam],
                  outputs=[overlay, crops, heatmaps, swatches, catalogue, record])
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_ui().launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
