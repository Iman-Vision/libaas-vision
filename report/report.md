# Libaas Vision: Garment Segmentation and Attribute Extraction for Eastern and Western Clothing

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

![System overview](../results/figures/pipeline.png)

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

  The student is first trained on ATR alone. The teacher then labels 800 Pakistani brand photos
  (a public collection of e-commerce photos), and the student is fine-tuned on ATR plus those
  teacher labels, with each Pakistani photo shown 5 times per epoch so the eastern photos are not
  drowned out by 14k western ones (section 5.1b). The team's own photos can be added the same way.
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
| Pakistani brand photos (`mohummadmahad/pakistani_fashion_dataset`) | Eastern outfits, labelled by the teacher | 800 sampled of ~10,000 | Brand studio and lifestyle shoots; random 70/15/15 split (no brand field, so one shoot can span splits) |
| ATR human parsing | Student training and test (mostly western) | 17,706 (14,164 / 1,770 / 1,772) | Full-body street and fashion photos |
| Fashion Product Images (small) | Type/pattern classifier | 44,072 (clothing and footwear subset used) | Product photos on white backgrounds |

## 5. Results and analysis

Tables are generated from `results/*.csv` with `python -m src.report_tables`; rerun it after each training or evaluation run.

### 5.1 Segmentation (test set)

<!-- auto:seg -->
ATR test split, 300 images:

| Method | mIoU | Garment mIoU | Pixel acc. | upper | lower | dress | dupatta | footwear |
|---|---|---|---|---|---|---|---|---|
| Baseline 1: classical, no skin removal | 0.245 | 0.133 | 0.772 | 0.262 | 0.216 | 0.000 | 0.014 | 0.175 |
| Baseline 1: classical, with skin removal | 0.251 | 0.134 | 0.806 | 0.269 | 0.226 | 0.000 | 0.010 | 0.164 |
| **Our U-Net, ATR only** | 0.659 | 0.597 | 0.956 | 0.688 | 0.720 | 0.498 | 0.403 | 0.676 |
| Our U-Net, ATR + Pakistani teacher labels | 0.461 | 0.363 | 0.916 | 0.477 | 0.507 | 0.154 | 0.058 | 0.619 |
<!-- /auto -->

![IoU per garment class](../results/figures/iou_per_class.png)

![Qualitative results on ATR test photos (faces blurred)](../results/figures/qualitative.png)

![Our U-Net training curve](../results/figures/training_curve.png)

**Our U-Net versus the classical baseline.** Our U-Net, trained from random weights for 20 epochs,
reaches **mIoU 0.659** and **95.6% pixel accuracy** on 300 held-out ATR test photos. The classical
baseline reaches mIoU 0.251 and 80.6%. Over the five garment classes the gap is wider still
(0.597 vs 0.134, 4.5 times higher). The two classes that rules cannot handle show the
difference most clearly:

- **dress:** IoU 0.50 vs 0. A one-piece dress looks like a top and skirt of the same colour, and
  only a learned model can tell them apart from shape.
- **dupatta/scarf:** IoU 0.40 vs 0.01. A narrow scarf across the body is a thin shape that colour
  clustering misses.

These ATR numbers are for the model trained on ATR alone; section 5.1b covers the version
fine-tuned on Pakistani photos. The training curve shows validation mIoU rising steadily to 0.625 (epoch 18) and then
levelling off, with no sign of overfitting: training and validation stay within 0.04 of each
other. More epochs or a wider network would likely add a few points.

**Classical baseline: what skin removal fixed.** The first classical run showed that GrabCut keeps
the whole person, while ATR counts skin (face, arms, legs) as background. We added a classic YCrCb
skin threshold, which keeps any garment that is mostly skin-coloured so beige and peach clothes
survive. This raised pixel accuracy from 0.772 to 0.806 (the "no skin removal" row was scored on the
first 200 of the same test photos).

### 5.1b Eastern outfits: what the VLM teacher adds

The teacher (Qwen3-VL + SAM) labelled 800 Pakistani brand photos
(`mohummadmahad/pakistani_fashion_dataset`). It skipped 130 photos with no full outfit (jewellery
and face close-ups), leaving **670 labelled outfits**: 469 for training, 100 for validation and
101 for testing. We scored our ATR-only U-Net on the 101 test photos, fine-tuned it for 6 epochs on
ATR plus the 469 teacher-labelled photos (each shown 5 times per epoch), and scored it again:

<!-- auto:pk -->
Pakistani brand photos, test split (101 images), scored against the teacher's masks:

| Method | mIoU | Garment mIoU | Pixel acc. | upper | lower | dress | dupatta | footwear |
|---|---|---|---|---|---|---|---|---|
| Baseline 1: classical | 0.226 | 0.115 | 0.728 | 0.248 | 0.168 | 0.000 | 0.015 | 0.144 |
| Our U-Net, ATR only (western) | 0.355 | 0.251 | 0.794 | 0.294 | 0.436 | 0.065 | 0.019 | 0.442 |
| **Our U-Net, ATR + Pakistani teacher labels** | 0.510 | 0.429 | 0.882 | 0.543 | 0.549 | 0.105 | 0.500 | 0.446 |
<!-- /auto -->

![Our U-Net before and after the teacher's Pakistani labels (faces blurred)](../results/figures/pk_examples.png)

**The western-only model cannot see a dupatta.** Trained only on ATR, our U-Net scores **0.02 IoU
on dupattas** in Pakistani photos. It labels a draped dupatta and a long kameez as one "dress"
(see the examples above). This is the gap our problem statement describes, measured directly.

**The teacher's labels close most of it.** After fine-tuning on 469 teacher-labelled photos:
- **dupatta rises from 0.02 to 0.50**, the biggest change in the table,
- kameez (upper) almost doubles, from 0.29 to 0.54,
- overall mIoU rises by 44% (0.355 to 0.511), and pixel accuracy from 79% to 88%.

No mask was drawn by hand for this: the large pretrained model taught our small model a garment
class that no public dataset contains.

**The cost: forgetting western clothes.** On the ATR test photos the fine-tuned model drops from
mIoU 0.659 to 0.461. Scarf falls from 0.40 to 0.06 and dress from 0.50 to 0.15 (table 5.1). Two
causes add up:
1. **The fine-tune was aggressive:** learning rate 3e-4 and Pakistani photos repeated 5 times.
   This is classic catastrophic forgetting.
2. **The labels disagree:** the teacher marks a dupatta as a large drape over the body, while ATR's
   "scarf" is a narrow strip, and a Pakistani long kameez sits where ATR would draw a dress. The
   model cannot satisfy both definitions of the same class at once.

We deliver the fine-tuned model, because the project is about eastern outfits. The remedy for
forgetting is known and is our first next step: a gentler fine-tune (learning rate 1e-4, repeat
2, more epochs) on more teacher-labelled photos.

**Caveat:** the Pakistani scores are measured against the teacher's masks, not hand-drawn ones,
so they measure agreement with the teacher. Hand-checking the 101 test masks would make them
stricter.

### 5.2 Garment type and pattern

<!-- auto:classifier -->
Fashion Product Images test split (1961 images):

| Model | Type acc. | Type macro-F1 | Pattern acc. | Pattern macro-F1 |
|---|---|---|---|---|
| **Our CNN (scratch)** | 0.879 | 0.848 | 0.857 | 0.821 |
| HOG + SVM | 0.767 | 0.662 | 0.723 | 0.676 |
<!-- /auto -->

Our CNN, trained from random weights for 15 epochs on a T4 GPU, reaches **87.9% type accuracy
(macro-F1 0.848)** across 19 garment types, against 76.7% (macro-F1 0.662) for HOG + linear SVM:
a gain of 11.2 points in accuracy and 0.19 in macro-F1. The gap is largest in macro-F1, so the CNN's
advantage is on the rarer, visually similar types (kurta vs tunic vs top), where hand-crafted
gradients carry too little information. On pattern the CNN also leads (macro-F1 0.821 vs 0.676),
although pattern labels come from keywords in product names and are therefore noisy. A shorter
run on a laptop CPU (12 epochs, fewer images per type) gave 86.9% type accuracy: most of the
accuracy comes from the model, not from the GPU.

### 5.3 Speed

<!-- auto:speed -->
| Method | Seconds/image (GPU) | FPS (GPU) | Seconds/image (CPU) | FPS (CPU) |
|---|---|---|---|---|
| Baseline 1: classical | 3.017 | 0.3 | 2.180 | 0.5 |
| **Our U-Net (scratch)** | 0.275 | 3.6 | 0.496 | 2.0 |
<!-- /auto -->

Our U-Net is **11 times faster than the classical pipeline on a GPU** (0.27 s vs 3.0 s per
image) and **4.4 times faster on a laptop CPU** (0.50 s vs 2.18 s), about 2 frames per second
on an ordinary laptop with no GPU. GrabCut's iterative graph cuts are the classical pipeline's
bottleneck. The U-Net's cost is a single fixed-size forward pass, so its time barely varies
between images (standard deviation 0.06 s vs 1.1 s). Times cover the whole pipeline, from
pre-processing to the JSON record, including colours and the CNN type labels.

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

Our U-Net, worst ATR test images (`results/failures/B_worst_atr.png`; median per-image mIoU 0.695,
worst 0.25):

- **Dress versus top and skirt, in both directions:** this is the main remaining error. A
  printed jumpsuit is read as top and trousers, a fitted top over a flared skirt is read as one
  dress, and a long sundress with a different-coloured bodice is split. The boundary is a matter
  of garment construction, not appearance, and ATR has relatively few examples of each case.
- **Bold prints:** a large print can make one garment look like two, because the network learns
  colour edges as likely garment boundaries.
- **Tights and leg-wear:** dark tights are labelled as footwear or as part of the lower garment,
  because ATR labels them inconsistently.
- **What it no longer gets wrong:** background leakage and skin, the classical baseline's main
  errors, are almost absent. The network learned the person and skin boundaries from data.

![Our U-Net, worst ATR test images (faces blurred)](../results/failures/B_worst_atr.png)

### 5.5 Shop the look: retrieval quality (ablation)

We ran 300 held-out Fashion Product Images queries against a 4,825-product index (k = 5). A hit
counts as correct when it has the same article type, the same catalogue colour, or both:

<!-- auto:shop -->
| Features | Type P@5 | Colour P@5 | Type and colour P@5 |
|---|---|---|---|
| colour only | 0.476 | 0.459 | 0.249 |
| shape (CNN) only | 0.891 | 0.243 | 0.219 |
| **colour + shape (CNN) (ours)** | 0.729 | 0.468 | 0.353 |
<!-- /auto -->

![Shop the look retrieval ablation](../results/figures/retrieval.png)

Each signature captures a different half of "similar": the shape features find the right kind of
garment, and the LAB histogram finds the right colour. Combining them gives the best match on both
together (0.353 vs 0.249 for colour alone, +42% relative).

**Our CNN versus HOG as the shape features.** With HOG, the same evaluation gave type P@5 0.795
and type-and-colour P@5 0.324. Swapping in our trained CNN's pooled features raises these to
**0.891** and **0.353**. The classifier we trained for type labels therefore also improves visual
search, without being trained for retrieval.

### 5.6 Why our U-Net is the delivered model

Our U-Net is the delivered model because it wins on every measure that matters for the use case:

1. **Accuracy:** mIoU 0.659 vs 0.251 for the classical pipeline, and garment mIoU 4.5 times
   higher. It is the only method that can find dresses and scarves at all.
2. **Speed:** 0.5 s per image on a laptop CPU, so the live webcam demo runs without a GPU. The
   classical pipeline is 4.4 times slower, and the VLM teacher needs a GPU with about 10 GB of
   memory for Qwen3-VL and SAM.
3. **Our own model:** it is trained from random weights on public data. No pretrained network is
   needed at run time, so it is small (31 MB) and fully under our control.
4. **It learns new garments from the teacher:** 469 teacher-labelled Pakistani photos raised
   dupatta IoU from 0.02 to 0.50, with no hand-drawn masks (section 5.1b).

The classical pipeline remains useful as a no-training baseline and for explaining what each
CV step contributes.

## 6. Ethical considerations

- **Privacy:** photos of people are used only for research. The demo blurs faces by default and
  never stores webcam frames.
- **Bias:** public models and datasets (including ATR) are mostly western clothing and lighter skin
  tones. We report per-class results to expose this, and our eastern photos partly correct it.
  Remaining bias should be stated with the results.
- **Data licensing:** the Pakistani brand photos belong to the brands (the public collection is
  openrail-licensed, but not the photos), and ATR is for research use only. Neither is
  redistributed: only download scripts and file lists are in the repository.
- **Misuse:** the system describes clothing, not people. It should not be used for surveillance,
  profiling or identity tracking.

## 7. Conclusion

We built Libaas Vision, an end-to-end system that decomposes an outfit photo into garments and
describes each one. Its core is our own U-Net, trained from scratch, which segments upper, lower,
dress, dupatta/scarf and footwear with mIoU 0.659 on held-out photos: 2.6 times the classical
baseline overall and 4.5 times on the garment classes, at 2 frames per second on a laptop CPU.
Our own garment CNN, also trained from scratch, labels type and pattern with 87.9% type accuracy
against 76.7% for HOG + SVM. On top of the segmentation, the Style Studio turns the result into
applications: texture-preserving recolouring, explainable colour-harmony advice, and visual
search, where fusing colour and CNN shape features improves "right type and right colour"
precision by 42% over colour alone.

Teacher–student training worked: 469 Pakistani photos labelled by Qwen3-VL + SAM raised our
U-Net's dupatta IoU on Pakistani photos from 0.02 to 0.50, and overall mIoU by 44%.

**Limitations.**
- Fine-tuning on the Pakistani photos made the model forget part of what it knew about western
  clothes (ATR mIoU 0.659 to 0.461), partly because the teacher's dupatta and ATR's scarf are
  drawn differently.
- Pakistani scores are measured against teacher labels, not hand-checked ones.
- Dress versus top-and-skirt remains the main error.
- Pattern labels are noisy, because they come from product names.

**Next steps.**
1. Gentler fine-tuning (lower learning rate, fewer repeats) on 2,500 or more teacher-labelled
   photos, to keep the western accuracy while improving the eastern one.
2. Hand-check the 101 eastern test masks, so eastern results do not depend on the teacher.
3. Add shape cues such as a waist line, or train longer, to reduce dress confusion.
4. Feed the per-garment JSON records into our FYP's interpretable outfit recommender.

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
