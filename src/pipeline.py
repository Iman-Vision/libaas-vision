"""End-to-end pipeline: run_pipeline(image, approach) -> masks, crops, JSON, overlay.

Stages: pre-processing -> segmentation -> post-processing -> attributes (colours, type,
pattern, optional Grad-CAM) -> output.

Segmentation approaches (the project trains B, our own model, from the labels of C):
  A  classical baseline: GrabCut + edges + LAB k-means, no learning
  B  student (ours): U-Net trained from scratch on teacher labels
  C  teacher: Qwen3-VL + SAM, pretrained and zero-shot (needs a GPU)
"""

import time
from pathlib import Path

import cv2

from src import attributes, output, postprocess, preprocess, seg_classical
from src.config import load_config

APPROACHES = {
    "A": "classical baseline",
    "B": "our U-Net (student, trained from scratch)",
    "C": "VLM teacher (Qwen3-VL + SAM, GPU only)",
}


class Models:
    """Loads the trained models once, on first use. Missing classifier weights are
    allowed (type/pattern are then left out); missing U-Net weights only fail when
    approach B is asked for."""

    def __init__(self, cfg=None, device=None):
        self.cfg = cfg or load_config()
        self.device = device
        self._unet = self._cnn = self._teacher = None

    def _device(self):
        if self.device is None:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    @property
    def unet(self):
        if self._unet is None:
            path = Path(self.cfg["models"]["unet_weights"])
            if not path.exists():
                raise FileNotFoundError(
                    f"U-Net weights not found at {path}. Train them with "
                    "`python -m src.train_unet` (approach B).")
            from src.seg_unet import load_model
            self._unet = load_model(path, self._device())
        return self._unet

    @property
    def teacher(self):
        if self._teacher is None:
            from src.seg_vlm_sam import Teacher
            m = self.cfg["models"]
            self._teacher = Teacher(m["vlm"], m["sam_checkpoint"], m["sam_type"], self.device)
        return self._teacher

    @property
    def cnn(self):
        if self._cnn is None:
            path = Path(self.cfg["models"]["classifier_weights"])
            if not path.exists():
                return None
            from src.garment_classifier import load_cnn
            self._cnn = load_cnn(path, self._device()) or False   # False: checked, unusable
        return self._cnn or None


def segment(pre, approach, models, classes):
    if approach == "A":
        index, _ = seg_classical.segment(pre["full"], box=pre["box"], classes=classes)
        return index
    if approach == "B":
        from src.seg_unet import segment as unet_segment
        return unet_segment(pre["full"], models.unet, enhance=False)
    if approach == "C":
        from src.seg_vlm_sam import segment as teacher_segment
        # the teacher sees the unfiltered image, as when it labels the training photos
        return teacher_segment(pre["original"], models.teacher, classes)[0]
    raise ValueError(f"Unknown approach {approach!r}; choose from {sorted(APPROACHES)}")


def guess_style(index, classes, tags):
    """Eastern / Western / Fusion by votes: each classified garment type votes for its style,
    and a dupatta found by the segmentation over an upper garment or dress counts as two
    eastern votes (a long draped dupatta is the clearest sign of an eastern outfit, and the
    classifier sees only one crop at a time)."""
    from src.garment_classifier import TYPE_STYLE
    present = {classes[i] for i in set(index.ravel().tolist()) if i > 0}
    votes = {"Eastern": 0, "Western": 0}
    for garment, tag in (tags or {}).items():
        style = TYPE_STYLE.get(tag["type"])
        if style and not (garment == "dupatta" and style == "Western"):
            votes[style] += 1
    if "dupatta" in present and present & {"upper", "dress"}:
        votes["Eastern"] += 2
    if votes["Eastern"] > votes["Western"]:
        return "Eastern"
    if votes["Western"] > votes["Eastern"]:
        return "Western"
    return "Fusion" if votes["Eastern"] else None


def run_pipeline(image, approach="A", models=None, cfg=None, classify=True, with_gradcam=False,
                 image_id=None):
    """Run the whole pipeline on one BGR image.

    Returns a dict:
      index     uint8 class-index mask (size of the resized image)
      image     the resized input (BGR) that `index`, `overlay` and crops refer to
      overlay   coloured mask overlay (BGR)
      crops     {garment: crop BGR}
      heatmaps  {garment: Grad-CAM overlay BGR} (only if with_gradcam)
      record    JSON-serialisable outfit record
    """
    cfg = cfg or (models.cfg if models else load_config())
    models = models or Models(cfg)
    classes = cfg["classes"]
    t0 = time.perf_counter()

    pre = preprocess.preprocess(image, cfg.get("preprocess"))
    h, w = pre["full"].shape[:2]
    resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA) \
        if image.shape[:2] != (h, w) else image

    pre["original"] = resized
    index = segment(pre, approach, models, classes)
    post = cfg.get("postprocess", {})
    index = postprocess.postprocess(index, classes, min_area=post.get("min_blob_area", 500),
                                    smooth_kernel=post.get("smooth_kernel", 5))

    # colours from the unfiltered image: CLAHE shifts lightness, which changes colour names
    colours = attributes.garment_colours(resized, index, classes,
                                         k=cfg.get("attributes", {}).get("n_colours", 3))
    crops = {g: c for g, (c, _) in output.garment_crops(resized, index, classes).items()}

    tags, heatmaps = {}, {}
    cnn = models.cnn if classify else None
    if cnn is not None:
        from src.garment_classifier import predict
        for garment, crop in crops.items():
            tags[garment] = predict(cnn, crop, garment)
            if with_gradcam:
                from src.gradcam import gradcam, overlay_heatmap
                cam, _ = gradcam(cnn, crop, head="type", garment=garment)
                heatmaps[garment] = overlay_heatmap(crop, cam)

    style = guess_style(index, classes, tags)
    seconds = time.perf_counter() - t0
    record = output.outfit_record(index, classes, colours=colours, tags=tags or None,
                                  approach=approach, image_id=image_id, seconds=seconds,
                                  style=style)
    record["person_detected"] = bool(pre["detected"])
    return {"index": index, "image": resized, "overlay": output.overlay(resized, index, classes),
            "crops": crops, "heatmaps": heatmaps, "record": record}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run the outfit decomposer on one image")
    parser.add_argument("image")
    parser.add_argument("--approach", default="A", choices=sorted(APPROACHES))
    parser.add_argument("--out", default="results/demo")
    parser.add_argument("--gradcam", action="store_true")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Cannot read {args.image}")
    res = run_pipeline(img, args.approach, with_gradcam=args.gradcam,
                       image_id=Path(args.image).name)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    cv2.imwrite(str(out / f"{stem}_{args.approach}_overlay.png"), res["overlay"])
    for g, crop in res["crops"].items():
        cv2.imwrite(str(out / f"{stem}_{args.approach}_{g}.png"), crop)
    print(output.to_json(res["record"], out / f"{stem}_{args.approach}.json"))


if __name__ == "__main__":
    main()
