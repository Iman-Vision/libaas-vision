# Pakistani Outfit Decomposer: Project Plan and Execution

**Course:** AIL-304 Computer Vision Lab, BS (AI) 7
**Instructor:** Amna Iftikhar
**Team:** Syeda Rimsha Ahmed Zaidi, Alishba Tahir, Iman Imran
**Marks:** 20
**Due date:** _TBD (brief says 11-12-2026, to confirm)_
**Proposal approved:** _TBD_

---

## 1. Goal

Build a system that takes a full-outfit photo of Pakistani clothing and separates it into
**kameez/kurta, shalwar/trousers, dupatta and footwear**, then labels each piece with its
**type and main colours**. Show it working live on unseen photos and webcam input.

## 2. What the brief requires (and where we cover it)

| Brief requirement | How we meet it | Plan phase |
|---|---|---|
| Real or self-collected dataset, described | 150–300 own outfit photos + Fashion Product Images (small) | Phase 1 |
| Full pipeline: pre-processing, core algorithm, post-processing, output | Pre-processing → segmentation → mask clean-up → attributes → overlay/JSON/Gradio | Phase 2 |
| Compare at least two approaches and justify | Classical (GrabCut) vs U-Net trained from scratch, optional pretrained reference (Qwen3-VL + SAM) | Phase 2–3 |
| Quantitative metrics + failure analysis | IoU per class, mIoU, pixel accuracy, type accuracy/F1, FPS | Phase 3 |
| Demo on unseen data | Gradio app with upload + webcam | Phase 3 |
| Ethics (privacy, bias, misuse) | Section in report, face blur option, no webcam storage | Phase 4 |
| Report, source code, README, dataset details, member contributions | Phase 4 deliverables | Phase 4 |

## 3. Marks and priorities

| Component | Marks | What earns it |
|---|---|---|
| Project proposal | 2.5 | Already written, needs approval |
| Pipeline design & algorithmic correctness | 5 | Clean, well-justified pipeline stages |
| Implementation, performance & demo | 5 | Working app, good numbers, smooth live demo |
| Team collaboration | 5 | Clear roles, shared repo, each member can explain their part |
| Report | 2.5 | All required sections, results and analysis |

**Priority:** Phases 2 and 3 carry the most marks. A working two-approach pipeline with a
reliable demo beats an unfinished three-approach one.

## 4. Roles (suggested, confirm with team)

| Member | Owns |
|---|---|
| Member A | Data collection, labelling, dataset split, dataset section of report |
| Member B | Segmentation approaches (classical, VLM + SAM, SegFormer), evaluation |
| Member C | Attribute stage, Gradio demo, README, ethics section |

Everyone writes their own contribution paragraph and can explain the whole pipeline in the viva.

## 5. Built from scratch

Both compared segmentation approaches and the garment classifier are our own work, not
pretrained models: approach A uses only classical OpenCV operations, approach B is a U-Net we
write and train from random weights, and the type/pattern classifier is a small CNN trained from
random weights (compared against HOG + SVM). Pretrained models are used only as tools around
that work: Qwen3-VL + SAM pre-label masks for hand correction, give zero-shot type tags to
compare our CNN against, and serve as an optional reference baseline (approach C).
The proposal named Qwen3-VL + SAM and SegFormer as approaches, so tell the instructor about
this change.

## 5a. Tools and setup

- **Code:** Python, one shared GitHub repo, Google Colab (T4 GPU) for heavy models
- **Libraries:** OpenCV, NumPy, scikit-learn, PyTorch, Gradio; Hugging Face `transformers` and `segment-anything` only for the labelling helper and reference baseline
- **Models (ours, from scratch):** U-Net (segmentation), small CNN (garment type and pattern)
- **Pretrained, as tools only:** Qwen3-VL (pre-label boxes, zero-shot tags), SAM (box → mask)
- **Labelling:** CVAT or Roboflow with SAM-assisted outlining
- **Repo:** one GitHub repo, `libaas-vision` (github.com/Iman-Vision/libaas-vision). Full git
  workflow is in section 6.

---

## 6. Git workflow

The plan is built so every checklist task is **one commit**, every group of tasks is **one branch
and one pull request**, and every phase ends with a **tag** on `main`.

### 6.1 Repo layout

```
libaas-vision/
  .gitignore
  README.md
  requirements.txt
  configs/              # class list, paths, model names (small YAML files)
  data/
    README.md           # where to download the data, split rules
    metadata.csv        # one row per image (committed, small)
    splits/             # train.txt, val.txt, test.txt (committed)
    raw/  masks/        # NOT committed (copyrighted, large): lives in shared Google Drive
  notebooks/            # Colab notebooks, outputs cleared before commit
  src/
    preprocess.py
    seg_classical.py
    seg_unet.py
    seg_vlm_sam.py      # optional pretrained reference
    postprocess.py
    attributes.py
    pipeline.py         # run_pipeline(image, approach)
    evaluate.py
  tests/                # smoke tests for the pipeline
  app/app.py            # Gradio demo
  results/              # metrics CSVs and small figures (committed)
  report/               # report source and final PDF
```

### 6.2 Branches

| Branch | Purpose | Rule |
|---|---|---|
| `main` | Always working, always demo-ready | Protected. Changes only through pull requests |
| `feat/<name>` | New code (e.g. `feat/seg-classical`) | One branch per task group in the checklist |
| `data/<name>` | Dataset scripts, metadata, splits | Never commit images or masks |
| `docs/<name>` | Report and README | |
| `exp/<name>` | Evaluation runs, metrics CSVs, figures | Commit results, not weights |
| `chore/<name>` | Setup, configs, requirements, release | |
| `fix/<name>` | Bug fixes found after merge | Small, merged quickly |

Branches are short-lived: create from the latest `main`, merge within a day or two, then delete.

### 6.3 Commits

- One checklist task = one commit (or a few small ones). The checklist gives a message for each.
- Message style: `type(scope): what changed`, e.g. `feat(seg): add GrabCut from person box`.
  Types: `feat`, `fix`, `data`, `docs`, `test`, `exp` (experiments/results), `chore` (setup, configs).
- Commit messages show who did what, which supports the **Team Collaboration (5 marks)** and the
  member contributions section.

### 6.4 Pull requests and reviews

- Open a PR when a branch's tasks are done. Title = branch goal, body = ticked tasks.
- **Another team member reviews and merges** (never merge your own PR). This spreads knowledge for the viva.
- Before merging: code runs on one test image, notebook outputs cleared, no data or weights added.
- Use **squash and merge** so `main` has one clean commit per branch.

### 6.5 Tags at phase checks

| Tag | Meaning |
|---|---|
| `v0.1-setup` | Repo, Colab and labelling ready (Gate 0) |
| `v0.2-dataset` | Splits and metadata committed (Gate 1) |
| `v0.3-pipeline` | Two approaches run end-to-end (Gate 2) |
| `v0.4-eval-demo` | Results and Gradio demo working (Gate 3) |
| `v1.0-submission` | Final code, README and report (Gate 4). Submit this tag |

If something breaks before the demo, check out the last tag.

### 6.6 What stays out of git

`.gitignore` covers: `data/raw/`, `data/masks/`, `*.pt`, `*.pth`, `*.safetensors`, `*.ckpt`,
`checkpoints/`, `wandb/`, `runs/`, `__pycache__/`, `.ipynb_checkpoints/`, `.env`, `*.zip`,
webcam captures. Images, masks and model weights live in a shared Google Drive folder; the repo
stores only the paths (in `configs/`) and download steps (in `data/README.md`).

### 6.7 Working from Colab

1. Clone the repo in Colab and mount Drive for data and weights.
2. Work on your own branch: `git checkout -b feat/<name>`.
3. Move reusable code from notebooks into `src/` before committing.
4. Clear notebook outputs, commit, push with a personal access token stored in Colab Secrets.

### 6.8 Who owns which branches (suggested)

| Member | Branches |
|---|---|
| Member A (data) | `data/collection`, `data/labelling`, `data/splits`, `docs/dataset` |
| Member B (segmentation) | `feat/preprocess`, `feat/seg-classical`, `feat/seg-unet`, `feat/seg-vlm-sam`, `feat/evaluate` |
| Member C (attributes + demo) | `feat/postprocess`, `feat/attributes`, `feat/output`, `feat/app`, `docs/readme` |

---

---

## 7. Execution, phase by phase

### Phase 1: Dataset

**Branches:** `data/collection`, `data/labelling`, `data/splits` · **Tag at end:** `v0.2-dataset`

**Aim:** a labelled, split Pakistani outfit dataset.

1. Collect 150–300 full-outfit photos from public brand pages (coordinated sets) plus team photos.
   Record source, brand, lighting and pose for each image in a CSV.
2. Run a 20-photo pilot of Qwen3-VL + SAM to see how good the auto masks are.
3. Pre-label all photos with Qwen3-VL + SAM, then correct masks by hand in CVAT/Roboflow.
   Classes: `background, kameez, shalwar, dupatta, footwear`.
4. Hand-check **every** test-set mask so evaluation is not biased toward the VLM.
5. Split 70/15/15 train/val/test with **no brand in both train and test**.
6. Download Fashion Product Images (small) for the attribute stage.

**Exit check:** masks exported in one format, splits saved, dataset table (source, size, conditions) written.
**Fallback trigger:** if fewer than ~100 photos are labelled by the end of Phase 1's time box, switch to the
single-garment fallback (GrabCut vs U2Net-cloth, HOG+SVM vs MobileNet on Fashion Product Images).

### Phase 2: Pipeline and segmentation approaches

**Branches:** `feat/preprocess`, `feat/seg-classical`, `feat/seg-unet`, `feat/postprocess`, `feat/attributes`, `feat/output`, then optional `feat/seg-vlm-sam` · **Tag at end:** `v0.3-pipeline`

**Aim:** every pipeline stage working end-to-end on one image, for at least two approaches.

1. **Pre-processing:** resize, bilateral filter, CLAHE on L channel, person detection and crop.
2. **Approach A, classical:** GrabCut from the person box, Canny edges + body-proportion rules to split
   upper and lower body, k-means in LAB to separate the dupatta, morphological open/close.
3. **Approach B, U-Net from scratch:** our own U-Net (PyTorch), random initial weights, trained on the
   train split with heavy augmentation (flips, scale/crop, colour jitter) at a modest resolution
   such as 256×384. Loss: cross-entropy + Dice to help the small dupatta and footwear classes.
4. **Approach C, pretrained reference (optional):** prompt Qwen3-VL for one box per garment, SAM turns
   each box into a mask (reuses `src/label_assist.py`). Shows how our from-scratch models compare
   with large pretrained ones. Do this only once A and B work.
5. **Post-processing:** remove small blobs, fill holes, resolve overlaps, smooth edges.
6. **Attributes:** dominant colours per piece by k-means in LAB and map to colour names; garment type
   and pattern from our own small CNN trained from scratch on Fashion Product Images, compared with a
   HOG + SVM baseline and with Qwen3-VL zero-shot tags.
7. **Output:** coloured overlay, per-piece crops, one JSON record per outfit, Grad-CAM (our own
   implementation) for the CNN.

**Exit check:** `src/pipeline.py` `run_pipeline(image, approach)` returns masks, crops, JSON and overlay for A and B.

### Phase 3: Evaluation and demo

**Branches:** `feat/evaluate`, `exp/results`, `feat/app` · **Tag at end:** `v0.4-eval-demo`

**Aim:** numbers that justify the final choice, and a demo that works live.

1. Run all approaches on the held-out test set. Report IoU per class, mIoU, pixel accuracy.
2. Attribute stage: type accuracy and macro-F1, colour agreement with hand labels.
3. Speed: seconds per image and FPS on Colab T4 and on CPU.
4. Failure analysis: group bad cases by cause (dupatta over kameez, similar colours, busy background,
   poor light, unusual pose). Save example images for each.
5. Choose the final approach on the accuracy-versus-speed trade-off and write down why.
6. Build the Gradio app: upload + webcam, approach selector, overlay, crops, JSON, colour swatches,
   optional face blur toggle.
7. Test the app on photos the model has never seen.

**Exit check:** results tables and figures saved in `results/`, app runs end-to-end without errors.

### Phase 4: Report, code submission and viva

**Branches:** `docs/report`, `docs/readme`, `chore/release` · **Tag at end:** `v1.0-submission`

**Aim:** everything the brief asks to submit, ready on time.

1. Report sections (required order): title page, introduction, objectives, problem statement,
   methodology, results and analysis, ethical considerations, conclusion, references.
2. Add a member contribution section.
3. README: setup, how to run each approach, how to launch the demo, dataset details and licensing note.
4. Clean the repo, pin requirements, check that a fresh Colab can run it.
5. Rehearse the live demo with a backup (saved images and a recorded run) in case the webcam fails.
6. Viva prep: each member can explain every pipeline stage and why the final approach was chosen.

**Exit check:** report PDF, repo link/zip, demo rehearsed.

---

## 8. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Labelling too slow | Narrow to single-garment fallback on Fashion Product Images |
| U-Net from scratch underfits on ~200 photos | Lower resolution, stronger augmentation, fewer channels; report it honestly as a finding |
| Qwen3-VL too heavy for Colab | Use a smaller Qwen-VL variant; it is only a labelling helper and optional baseline |
| Webcam fails in demo | Pre-recorded video and saved test images |
| Copyright on brand photos | Research use only, not redistributed, stated in README and report |

## 9. Ethics notes for the report

- **Privacy:** photos used only for research, optional face blur, no webcam footage stored.
- **Bias:** public models favour Western clothing and lighter skin; per-class results expose this.
- **Licensing:** brand photos are copyrighted, dataset not redistributed.
- **Misuse:** describes clothing, not people; not for surveillance or identity tracking.

## 10. Link to FYP

This is a module of the team's FYP on interpretable outfit recommendation. The segmenter, attribute
tags and dataset feed the FYP. The overlap is declared in the report.
