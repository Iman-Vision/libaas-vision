# Outfit Decomposer: Garment Segmentation and Attribute Extraction for Eastern and Western Clothing

**Course:** AIL-304 Computer Vision Lab, BS (AI) 7
**Instructor:** Amna Iftikhar
**Team:** Syeda Rimsha Ahmed Zaidi, Alishba Tahir, Iman Imran
**Repository:** https://github.com/Iman-Vision/libaas-vision

---

## 1. Introduction

Online clothing stores and resale apps describe every product with structured data: which
garments an outfit contains, their types and their colours. In Pakistan, where most outfits are
multi-piece (kameez, shalwar and dupatta) and western clothing is sold alongside them, this data is
still entered by hand. Computer vision could produce it automatically from a photo, but public
clothing models are trained on western datasets and handle eastern garments poorly.

This project builds an end-to-end computer vision system that takes a photo of a person and
decomposes the outfit into its garments (upper, lower, dress, dupatta/scarf, footwear). For each
garment it reports the main colours, type and pattern, and it labels the outfit as Eastern,
Western or Fusion. It works on uploaded photos and on live webcam input.

## 2. Problem statement

Public clothing segmentation models are trained on western datasets such as ATR. They have no class
for a dupatta: the closest class ("scarf") reaches only 0.29 IoU on the public SegFormer-B2 clothes
model. They also confuse a long kameez with a dress. As a result, there is no reliable way to turn
photos of Pakistani, or mixed eastern and western, outfits into item-level data for cataloguing,
search or outfit recommendation.

## 3. Objectives

1. Build a complete pipeline: pre-processing, garment segmentation, post-processing, attribute
   extraction and visual output.
2. Build our own segmentation model, trained from scratch, and compare it with a classical
   baseline and with a large pretrained model.
3. Build our own garment type and pattern classifier from scratch, and compare it with a classical
   HOG + SVM baseline.
4. Evaluate with per-class IoU, mIoU, pixel accuracy, type accuracy and macro-F1, colour
   agreement and speed (FPS), and analyse the failure cases.
5. Demonstrate the system live on unseen photos and webcam input.
6. Discuss the privacy, bias and data-licensing issues of the application.

## 4. Methodology

### 4.1 Pipeline overview

The system has **one model**, our U-Net, trained from scratch. Two other methods are used only to
build and judge it: the VLM teacher creates its training labels, and a classical pipeline is the
no-learning baseline it must beat. Both appear as comparison rows in the results (section 5), as
the brief requires, but they are not part of the delivered system.

```
photo ─► pre-processing ─► our U-Net ─► post-processing ─► attributes ─► output ─► Style Studio
          resize             (trained     blobs, holes      colours        overlay    recolour
          bilateral filter    from         overlaps          type+pattern   crops      harmony
          CLAHE (L channel)   scratch)     edge smoothing    style tag      JSON       shop the look
          person detection                                   Grad-CAM

training:   VLM teacher (Qwen3-VL + SAM) ─► labels ─► our U-Net
comparison: classical baseline  vs  our U-Net  vs  VLM teacher   (results only)
```

### 4.2 Garment classes

Each class covers both eastern and western garments: **upper** (kameez, kurta / shirt, top),
**lower** (shalwar, churidar / trousers, jeans, skirt), **dress** (frock / dress),
**dupatta** (dupatta, shawl / scarf), **footwear**, plus background.

### 4.3 Pre-processing

- **Resize:** the longer side is capped at 768 px, which keeps processing fast.
- **Bilateral filter** (d = 9, σ = 75): removes noise and fabric texture while preserving garment
  edges, which the later edge-based steps depend on.
- **CLAHE** on the L channel of CIE LAB (clip limit 2, 8×8 tiles): evens out lighting without
  shifting colours, since a and b are left unchanged.
- **Person detection:** the HOG + linear SVM people detector. The image is padded first so that
  a person filling the frame still fits the 64×128 detection window. If no person is found, the
  whole image is used.

### 4.4 Baseline 1 (comparison only): classical pipeline

1. **GrabCut** is initialised from the person box and separates the person from the background.
2. **Body-proportion split:** each row is scored by its Canny edge density inside the person
   mask, plus the LAB colour change between the rows above and below. The hem of the upper
   garment is the best-scoring row between 40% and 78% of the person's height. The ankle line is
   found the same way between 86% and 97.5%. Rows in the top 12% (the head) are excluded.
3. **Dupatta/scarf:** k-means (k = 3) clusters the LAB colours of the upper-body pixels. If the
   dominant cluster at the shoulders differs from the dominant cluster just above the hem
   (ΔE ≥ 20), that cluster is labelled dupatta.
4. **Morphology:** opening, then closing, with a 5×5 elliptical element.

The classical baseline needs no training data, but it cannot tell a dress from a top and skirt of the same
colour.

### 4.5 Baseline 2 and label source: the VLM teacher (Qwen3-VL + SAM)

Qwen3-VL, a pretrained vision-language model, is prompted in natural language to return one
bounding box per garment as JSON. SAM (Segment Anything) turns each box into a mask. Overlaps are
resolved by drape order: the dupatta lies over the upper garment, and footwear over the lower hem.
No training is needed, but the models are large and need a GPU.

### 4.6 Our model: U-Net student, trained from scratch

- **Architecture:** a four-level U-Net. Each encoder level is two 3×3 convolutions with batch
  normalisation and ReLU, followed by max pooling. The base width is 32 channels (7.8 M
  parameters). Transposed convolutions upsample, skip connections carry fine detail, and dropout is
  applied at the bottleneck.
- **Initialisation:** random (He). No pretrained weights are used.
- **Training data:** the student is designed to learn from two sources:
  - the public ATR dataset (17,706 photos with human-drawn masks, mapped to our classes), and
  - our own outfit photos labelled by the teacher, where a hand-corrected mask replaces the
    teacher's wherever one exists.

  **In this submission the student was trained on ATR only.** The teacher labelling pipeline
  (`src/label_assist.py`) is built and unit-tested, but our own eastern photo set was not
  collected in time, so no teacher labels were used yet. Adding them needs no code changes: label
  the photos with the teacher and resume training with `--data both`.
- **Input and augmentation:** 384×256 letterboxed input, with random flips, ±10° rotation, 0.8–1.2
  scaling, shifts and HSV colour jitter.
- **Loss:** cross-entropy weighted by inverse square-root class frequency, plus a soft Dice loss
  over the garment classes, which helps the small dupatta and footwear classes.
- **Optimisation:** AdamW (lr 1e-3, weight decay 1e-4) with a cosine schedule and mixed precision
  on a T4 GPU. The checkpoint with the best validation mIoU is kept.

### 4.7 Post-processing

Connected components under 500 px are removed, and enclosed holes are filled (only where they are
background). Overlaps are resolved by drape order, and edges are smoothed by taking the argmax of
Gaussian-blurred per-class masks.

### 4.8 Attribute extraction

- **Colours:** k-means in CIE LAB over each garment's pixels. Near-identical clusters (ΔE < 12)
  are merged, and each cluster is named by the nearest reference colour, using the Fashion Product
  Images colour names.
- **Type and pattern:** our own CNN, trained from scratch. It has four convolution blocks
  (32–256 channels), global average pooling and two heads, one for 19 garment types and one for 5
  patterns. It is trained on Fashion Product Images. Type labels come from `articleType`, and
  pattern labels from keywords in the product name. At inference, the types are restricted to the
  garment's class.
- **Baseline:** HOG descriptors plus an HSV colour histogram, fed to a linear SVM.
- **Style tag:** Eastern, Western or Fusion, from the predicted garment types.
- **Grad-CAM:** our own implementation. The last convolution layer's activations are weighted by
  the spatially averaged gradients, which shows where the CNN looked.

### 4.9 Output and demo

The system produces a coloured overlay, a crop of each garment, colour swatches and one JSON record
per outfit. A Gradio app accepts uploads and webcam input, runs our model, and
blurs faces by default (OpenCV Haar cascade).

### 4.10 Style Studio: from decomposition to use

The garment masks open up three applications. Each one uses classical, explainable computer
vision on top of the segmentation:

1. **Texture-preserving recolouring** ("show me this kameez in navy"). The garment's pixels are
   moved in CIE LAB: the mean chroma (a, b) moves to the target colour's, and the lightness moves
   part of the way. Each pixel keeps its offset from the garment mean, so folds, shading and print
   survive. The mask edge is feathered with a Gaussian so the new colour blends into the photo.
2. **Explainable colour harmony.** Each garment's dominant colour is converted to LCh. Low-chroma
   colours count as neutrals, and every pair of chromatic colours is classified by hue difference
   (monochrome, analogous, triadic, complementary or clash). The outfit score is the mean pair
   score. Every score names the rule that produced it ("analogous with the kameez: neighbouring
   hues blend smoothly"). The same scorer ranks named colours for a missing piece, for example
   which dupatta colour suits this kameez and shalwar. Explanations of this kind feed our FYP on
   interpretable outfit recommendation.
3. **Shop the look (visual search).** A garment crop is matched against about 4,800 catalogue
   products of the same garment class. The colour signature is a 4×6×6 LAB histogram of the
   product pixels (the white studio background is ignored), compared by histogram intersection.
   The shape and texture signature is HOG, or our CNN's pooled features once it is trained,
   compared by cosine similarity. The final score is a weighted sum of the two (0.6 colour,
   0.4 shape).

### 4.11 Datasets

| Dataset | Purpose | Size | Conditions |
|---|---|---|---|
| Own outfit photos | Eastern outfits; test set hand-checked | _N_ photos | Brand pages + team photos; varied light and poses; brand-aware 70/15/15 split |
| ATR human parsing | Student training and test (mostly western) | 17,706 (14,164 / 1,770 / 1,772) | Full-body street and fashion photos |
| Fashion Product Images (small) | Type/pattern classifier | 44,072 (clothing and footwear subset used) | Product photos on white backgrounds |

## 5. Results and analysis

Tables are generated from `results/*.csv` with `python -m src.report_tables`; rerun it after each training or evaluation run.

### 5.1 Segmentation (test set)

<!-- auto:seg -->
ATR test split, 200 images:

| Method | mIoU | Garment mIoU | Pixel acc. | upper | lower | dress | dupatta | footwear |
|---|---|---|---|---|---|---|---|---|
| Baseline 1: classical, no skin removal | 0.245 | 0.133 | 0.772 | 0.262 | 0.216 | 0.000 | 0.014 | 0.175 |
| Baseline 1: classical, with skin removal | 0.254 | 0.137 | 0.807 | 0.273 | 0.237 | 0.000 | 0.016 | 0.161 |
| **Our U-Net (scratch)** |  |  |  |  |  |  |  |  |
| Baseline 2: VLM teacher |  |  |  |  |  |  |  |  |
<!-- /auto -->

**Classical baseline:** The first run showed that GrabCut keeps the whole person, while ATR counts skin
(face, arms, legs) as background. We added a classic YCrCb skin threshold (keeping any garment that
is mostly skin-coloured, so beige and peach clothes survive). This raised pixel accuracy from 0.772
to 0.807 and improved the upper and lower classes. The rules approach stays limited, though: it
cannot predict `dress` at all (IoU 0), and colour-based dupatta detection rarely matches ATR's
narrow scarves (IoU 0.016). This motivates the learned student model.

### 5.2 Garment type and pattern

<!-- auto:classifier -->
| Model | Type acc. | Type macro-F1 | Pattern acc. | Pattern macro-F1 |
|---|---|---|---|---|
| **Our CNN (scratch)** |  |  |  |  |
| HOG + SVM |  |  |  |  |
<!-- /auto -->

### 5.3 Speed

<!-- auto:speed -->
| Method | Seconds/image (GPU) | FPS (GPU) | Seconds/image (CPU) | FPS (CPU) |
|---|---|---|---|---|
| Baseline 1: classical |  |  |  |  |
| **Our U-Net (scratch)** |  |  |  |  |
| Baseline 2: VLM teacher |  |  |  |  |
<!-- /auto -->

### 5.4 Failure analysis

Classical baseline, worst and best ATR test images (`results/failures/A_worst_atr.png`,
`results/failures/A_best_atr.png`):

- **Dresses (worst cases, mIoU around 0.10):** every one-piece dress is split into upper and lower
  at the strongest edge, because rules cannot tell a dress from a top and skirt.
- **GrabCut leaking into the background:** when the backdrop is close in colour to the
  clothes (a door or wall), the whole person box is kept and the backdrop is labelled as clothing.
- **Textured backgrounds:** grass and foliage next to the legs are absorbed into the lower garment.
- **Best cases (mIoU 0.64–0.77):** a separate top and bottom in contrasting colours, against a plain
  or distant background, where the hem row is clear.

Still to check for our U-Net, grouping the bad cases by cause:

- dupatta draped over the kameez in the same colour
- similar colours between garments
- busy backgrounds
- poor light
- unusual poses (sitting, side view)
- dress vs. top-and-skirt confusion

### 5.5 Shop the look: retrieval quality (ablation)

We ran 300 held-out Fashion Product Images queries against a 4,825-product index (k = 5). A hit
counts as correct when it has the same article type, the same catalogue colour, or both:

<!-- auto:shop -->
| Features | Type P@5 | Colour P@5 | Type and colour P@5 |
|---|---|---|---|
| colour only | 0.494 | 0.407 | 0.265 |
| shape (HOG) only | 0.795 | 0.185 | 0.161 |
| **colour + shape (HOG) (ours)** | 0.629 | 0.419 | 0.324 |
<!-- /auto -->

Each signature captures a different half of "similar": HOG finds the right kind of garment, and
the LAB histogram finds the right colour. Combining them gives the best match on both together, a
22% relative gain over the best single feature (0.324 vs 0.265). Replacing HOG with our trained
CNN's features is expected to raise type precision further (to be measured after training).

### 5.6 Why our U-Net is the delivered model

_Fill in with the numbers: our U-Net vs the classical baseline (accuracy gain, especially dress and
dupatta, which rules cannot handle) and vs the VLM teacher (how close it gets, and how many times
faster it is; it runs on a laptop CPU, while the teacher needs a GPU)._

## 6. Ethical considerations

- **Privacy:** photos of people are used only for research. The demo blurs faces by default and
  never stores webcam frames.
- **Bias:** public models and datasets (including ATR) are mostly western clothing and lighter skin
  tones. We report per-class results to expose this, and our eastern photos partly correct it.
  Remaining bias should be stated with the results.
- **Data licensing:** brand photos and ATR are for research use only and are not redistributed.
  Only file lists and download scripts are in the repository.
- **Misuse:** the system describes clothing, not people. It should not be used for surveillance,
  profiling or identity tracking.

## 7. Conclusion

_Summarise the results: how close our student gets to the teacher, how much faster it is, how it
compares with the classical baseline, and the main limitations and next steps (more eastern
photos, a finer dupatta boundary, pose robustness)._

## 8. Member contributions

_Each member writes their own paragraph._

- **Syeda Rimsha Ahmed Zaidi:**
- **Alishba Tahir:**
- **Iman Imran:**

## 9. Link to our FYP

This project is a module of our final year project on interpretable outfit recommendation. The
segmenter, attribute tags and dataset feed the FYP; we declare this overlap.

## References

1. O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional Networks for Biomedical Image
   Segmentation. MICCAI 2015.
2. A. Kirillov et al. Segment Anything. ICCV 2023.
3. Qwen Team. Qwen3-VL technical report, 2025.
4. C. Rother, V. Kolmogorov, A. Blake. GrabCut: Interactive Foreground Extraction using Iterated
   Graph Cuts. SIGGRAPH 2004.
5. N. Dalal, B. Triggs. Histograms of Oriented Gradients for Human Detection. CVPR 2005.
6. R. R. Selvaraju et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
   Localization. ICCV 2017.
7. X. Liang et al. Deep Human Parsing with Active Template Regression. TPAMI 2015 (ATR dataset).
8. G. Hinton, O. Vinyals, J. Dean. Distilling the Knowledge in a Neural Network. NIPS Workshop 2015.
9. E. Xie et al. SegFormer. NeurIPS 2021.
10. P. Aggarwal. Fashion Product Images Dataset, Kaggle, 2019.
11. K. Zuiderveld. Contrast Limited Adaptive Histogram Equalization. Graphics Gems IV, 1994.
