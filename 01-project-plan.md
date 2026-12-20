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
| Compare at least two approaches and justify | Our U-Net student vs its VLM teacher (Qwen3-VL + SAM) vs a classical baseline (GrabCut) | Phase 2–3 |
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

**Priority:** Phases 2 and 3 carry the most marks. All effort goes into one system (section 5);
the classical baseline is already finished and needs no more work.

## 4. Roles (suggested, confirm with team)

| Member | Owns |
|---|---|
| Member A | Data collection, labelling, dataset split, dataset section of report |
| Member B | Segmentation (teacher labelling runs, student training, classical baseline), evaluation |
| Member C | Attribute stage, Gradio demo, README, ethics section |

Everyone writes their own contribution paragraph and can explain the whole pipeline in the viva.

## 5. One system: a VLM teacher trains our own student model

The project is one pipeline built around **teacher–student training** (knowledge distillation):

1. **Teacher (pretrained, not ours):** Qwen3-VL finds a box per garment and SAM turns each box
   into a mask. It is accurate but large and slow, and needs a GPU.
2. **Labels:** the teacher labels every outfit photo. Training photos use its masks directly
   (spot-fixing obvious mistakes); every **test** mask is corrected by hand, so evaluation is fair.
3. **Student (ours, from scratch):** a U-Net we wrote, trained from random weights on those
   labels. It is small and fast enough for a live webcam on a laptop CPU.

The brief asks to compare at least two approaches. We compare three segmenters on the same
hand-checked test set, with almost no extra work:

| Approach | What it is | Role |
|---|---|---|
| A | Classical: GrabCut + edges + body proportions + LAB k-means | Baseline, no learning (done) |
| **B** | **Our U-Net student, trained from scratch** | **The main model** |
| C | Qwen3-VL + SAM teacher | Upper reference: how close does the student get, how much faster is it? |

The garment type/pattern classifier is also ours: a small CNN trained from scratch on
Fashion Product Images, compared against HOG + SVM and against Qwen3-VL zero-shot tags.

The proposal named SegFormer as the fine-tuned model; it is replaced by our own student,
so tell the instructor about this change.

## 5a. Tools and setup

- **Code:** Python, one shared GitHub repo, Google Colab (T4 GPU) for heavy models
- **Libraries:** OpenCV, NumPy, scikit-learn, PyTorch, Gradio; Hugging Face `transformers` and `segment-anything` only for the labelling helper and reference baseline
- **Models (ours, from scratch):** U-Net student (segmentation), small CNN (garment type and pattern)
- **Pretrained teacher:** Qwen3-VL (garment boxes, zero-shot tags) + SAM (box → mask)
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
2. Run a 20-photo pilot of the teacher (Qwen3-VL + SAM) to see how good its masks are.
3. Label all photos with the teacher (Colab). Training photos keep the teacher's masks; fix only
   obvious mistakes. Classes: `background, kameez, shalwar, dupatta, footwear`.
4. Correct **every** test-set mask by hand in CVAT/Roboflow (at least ~40), so evaluation is not
   biased toward the teacher.
5. Split 70/15/15 train/val/test with **no brand in both train and test**.
6. Download Fashion Product Images (small) for the attribute stage.

**Exit check:** masks exported in one format, splits saved, dataset table (source, size, conditions) written.
**Fallback trigger:** if fewer than ~100 photos are teacher-labelled (or fewer than ~30 test masks are
hand-checked) by the end of Phase 1's time box, switch to the
single-garment fallback (GrabCut vs U2Net-cloth, HOG+SVM vs MobileNet on Fashion Product Images).

### Phase 2: Pipeline and segmentation approaches

**Branches:** `feat/preprocess`, `feat/seg-classical`, `feat/seg-unet`, `feat/postprocess`, `feat/attributes`, `feat/output`, `feat/teacher-student` · **Tag at end:** `v0.3-pipeline`

**Aim:** every pipeline stage working end-to-end, with the student trained on teacher labels.

1. **Pre-processing:** resize, bilateral filter, CLAHE on L channel, person detection and crop.
2. **Approach A, classical baseline:** GrabCut from the person box, Canny edges + body-proportion rules to split
   upper and lower body, k-means in LAB to separate the dupatta, morphological open/close.
3. **Approach B, our student:** our own U-Net (PyTorch), random initial weights, trained on teacher
   labels (hand-corrected masks win where they exist) with heavy augmentation (flips, scale/crop, colour jitter) at a modest resolution
   such as 256×384. Loss: cross-entropy + Dice to help the small dupatta and footwear classes.
4. **Approach C, the teacher:** prompt Qwen3-VL for one box per garment, SAM turns each box into a
   mask (`src/seg_vlm_sam.py`, sharing code with `src/label_assist.py`). Needs a GPU.
5. **Post-processing:** remove small blobs, fill holes, resolve overlaps, smooth edges.
6. **Attributes:** dominant colours per piece by k-means in LAB and map to colour names; garment type
   and pattern from our own small CNN trained from scratch on Fashion Product Images, compared with a
   HOG + SVM baseline and with Qwen3-VL zero-shot tags.
7. **Output:** coloured overlay, per-piece crops, one JSON record per outfit, Grad-CAM (our own
   implementation) for the CNN.

**Exit check:** `src/pipeline.py` `run_pipeline(image, approach)` returns masks, crops, JSON and overlay for A, B and C.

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
| Labelling too slow | Train on teacher masks only; hand-check just the test set |
| Teacher masks too noisy to learn from | Hand-fix the worst training masks; report student accuracy against noise level |
| Student underfits on ~200 photos | Lower resolution, stronger augmentation, fewer channels; report it honestly as a finding |
| Qwen3-VL too heavy for Colab | Use the 2B Qwen3-VL variant |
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
