# libaas-vision: Outfit Decomposer

AIL-304 Computer Vision Lab project (BS AI 7). Team: Syeda Rimsha Ahmed Zaidi, Alishba Tahir,
Iman Imran. Instructor: Amna Iftikhar.

Give it a photo of a person, in an eastern (Pakistani) or western outfit. It finds each garment
(**upper, lower, dress, dupatta/scarf, footwear**), then reports each piece's main colours, its type
and pattern, and whether the outfit is **Eastern, Western or Fusion**. Output: a coloured mask
overlay, a crop of each garment, colour swatches and a JSON record.

**Why:** public clothing models are trained on western datasets. They have no dupatta class (the
closest, "scarf", scores 0.29 IoU) and mistake a long kameez for a dress. Online stores and resale
apps that sell Pakistani clothing still tag products by hand. This project turns a photo into
catalogue data for both eastern and western clothing.

## How it works

```
photo -> pre-process -> our U-Net -> clean masks -> colours, type, style -> overlay + JSON -> Style Studio
```

| Stage | File | What it does |
|---|---|---|
| Pre-processing | `src/preprocess.py` | Resize, bilateral filter, CLAHE on the LAB L channel, person detection |
| **Segmentation (our model)** | `src/seg_unet.py` | **Our U-Net, trained from scratch** (the student) |
| Label source | `src/label_assist.py`, `src/seg_vlm_sam.py` | Qwen3-VL + SAM teacher: labels training photos; comparison row in results |
| Baseline | `src/seg_classical.py` | Classical pipeline (GrabCut, Canny, LAB k-means, morphology): comparison row in results |
| Post-processing | `src/postprocess.py` | Remove blobs, fill holes, resolve overlaps, smooth edges |
| Attributes | `src/attributes.py`, `src/garment_classifier.py`, `src/gradcam.py` | LAB k-means colours; **our CNN** for type/pattern (vs HOG + SVM); Grad-CAM |
| Output | `src/output.py`, `src/pipeline.py` | Overlay, crops, JSON; `run_pipeline(image, approach)` |
| Evaluation | `src/evaluate.py` | IoU per class, mIoU, pixel accuracy, type accuracy/F1, colour agreement, FPS |
| Demo | `app/app.py` | Gradio app: upload or webcam, our model, face blur |
| Style Studio | `src/recolor.py`, `src/harmony.py`, `src/shop.py` | Texture-preserving recolouring, explainable colour-harmony advice, shop-the-look visual search |

### Teacher–student training

Our own model (B) learns from a large pretrained model (C):

1. **Teacher:** Qwen3-VL finds a box per garment and SAM cuts out its mask. It's accurate, but
   large and slow.
2. The teacher labels our outfit photos (`src/label_assist.py`). Test masks are corrected by hand.
3. **Student:** our U-Net is trained from random weights on those labels plus the public ATR
   dataset (17,706 photos, mostly western). It's small enough for a laptop webcam.

The delivered system is our U-Net only. For the evaluation, it is compared on the same test images
with the classical baseline (no learning) and the VLM teacher (upper reference).

## Garment classes

| Index | Class | Eastern | Western |
|---|---|---|---|
| 0 | background | | |
| 1 | upper | kameez, kurta | shirt, t-shirt, top, jacket |
| 2 | lower | shalwar, churidar | trousers, jeans, skirt, shorts |
| 3 | dress | frock, maxi | dress |
| 4 | dupatta | dupatta, shawl | scarf, stole |
| 5 | footwear | khussa, sandals | shoes, heels |

## Quick start on Windows: double-click `run.bat`

`run.bat` does everything that is still missing, skips what is already done, then opens the
demo app in the browser:

1. creates `configs/local.yaml` and installs the packages
2. downloads Fashion Product Images
3. trains our garment classifier (about 1 hour the first time; resumes if stopped)
4. builds and scores the shop-the-look index
5. evaluates the classical baseline and, once `unet_scratch.pt` is present, our U-Net
6. refreshes the report's tables, then starts the app

Run it again any time: finished steps are skipped, so it goes straight to the app.
`python -m src.run_all --status` shows what is done. Data and weights live in `local_data/`
(ignored by git). Our U-Net is trained on Kaggle (below); put the downloaded `unet_scratch.pt`
in `local_data/weights/` and the next `run.bat` evaluates it and uses it in the app.

## Setup

Python 3.10+.

```bash
git clone https://github.com/Iman-Vision/libaas-vision.git
cd libaas-vision
pip install -r requirements.txt
```

By default, data and weights paths point at the shared Google Drive folder, which is what
Colab uses. To run on a laptop, copy `configs/local.example.yaml` to `configs/local.yaml`
(it's ignored by git) and set `drive_root` to a local folder.

## Train (Kaggle, free GPU)

Open `notebooks/02_train_on_kaggle.ipynb` on Kaggle (File > Import Notebook). In the right panel,
set **Accelerator: GPU T4 x2** and **Internet: On** (this needs a phone-verified account), then
**Run All**. It downloads the public data, trains our U-Net and our garment classifier from
scratch, evaluates them and builds the shop-the-look index. Training is resumable: if the session
stops, run all again and it continues. Download `weights/` and `results/` from the Output tab.
To run the steps one at a time:

```bash
python -m src.download_atr                 # ATR people photos with garment masks
python -m src.download_fpi                 # Fashion Product Images (classifier data)
python -m src.train_unet --data both       # our U-Net student
python -m src.train_classifier             # our garment CNN + HOG + SVM baseline
```

With our own outfit photos, add these steps first:

```bash
python -m src.label_assist                 # teacher labels every photo (GPU)
python -m src.make_splits --masks <drive>/data/prelabels/masks   # brand-aware 70/15/15
python -m src.export_masks coco --src corrected.json             # hand-corrected test masks
```

## Run

```bash
python -m src.pipeline photo.jpg --approach A      # A classical, B our U-Net, C teacher
python -m app.app                                  # demo app (add --share on Colab)
python -m src.evaluate seg --data atr --approach A B
python -m src.evaluate speed --data atr --approach A B --device cpu
```

Style Studio (in the app, under the results):

```bash
python -m src.shop build        # index the catalogue once for shop-the-look search
python -m src.shop eval         # retrieval precision@5, colour vs shape vs both
```

Tests: `python -m pytest -q`

## Data

| Dataset | Use | Size | Source | Licence |
|---|---|---|---|---|
| Pakistani brand photos | Eastern outfits, labelled by the VLM teacher | 800 of ~10,000 | `mohummadmahad/pakistani_fashion_dataset` (Hugging Face) | Photos belong to the brands: research only, not redistributed |
| ATR human parsing | Student training data (mostly western) | 17,706 photos | `mattmdjaga/human_parsing_dataset` (Hugging Face) | Research only |
| Fashion Product Images (small) | Garment type/pattern classifier | 44,072 photos (clothing and footwear types used) | `ashraq/fashion-product-images-small` (Hugging Face) | Kaggle dataset licence |

Images, masks and weights live on Google Drive, never in git. The repo holds only
`data/metadata.csv`, the split lists in `data/splits/` and the download scripts.

## Ethics

- **Privacy:** photos are used for research only. Faces are blurred by default in the app, and
  webcam frames are never stored.
- **Bias:** public models favour western clothing and lighter skin tones. Per-class results expose
  this, and our eastern photos partly correct it.
- **Licensing:** brand photos and ATR are research-only and are not redistributed.
- **Misuse:** the system describes clothes, not people. It is not for surveillance or identity
  tracking.

## Links

This project is a module of the team's FYP on interpretable outfit recommendation, and the
overlap is declared in the report. Project plan: `01-project-plan.md`. Task list:
`02-task-checklist.md`.
