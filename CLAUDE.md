# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project state

Planning stage only: no code, `requirements.txt` or tests exist yet. The source of truth is:

- `01-project-plan.md`: goals, pipeline design, repo layout, git workflow, risks, ethics
- `02-task-checklist.md`: ordered tasks (66), each with its branch and exact commit message

Before starting work, find the next unticked task in `02-task-checklist.md` and follow its branch and commit message. Tick boxes (`[ ]` → `[x]`) as tasks complete. Update this file once real build/test commands exist.

## What is being built

"Pakistani Outfit Decomposer" (AIL-304 Computer Vision Lab course project, 3-person team, also a module of the team's FYP on interpretable outfit recommendation). Input: full-outfit photo or webcam frame. Output: per-garment masks for `background, kameez, shalwar, dupatta, footwear`, plus garment type and dominant colours per piece.

Pipeline stages (each its own module under `src/`, wired together by `run_pipeline(image, approach)` in `src/pipeline.py`):

1. `preprocess.py`: resize, bilateral filter, CLAHE on LAB L channel, person detection and crop
2. Segmentation, one module per approach (the brief requires comparing at least two):
   - A `seg_classical.py`: GrabCut from person box, Canny + body-proportion upper/lower split, LAB k-means to separate dupatta, morphology
   - B `seg_vlm_sam.py`: Qwen3-VL gives one box per garment, SAM turns each box into a mask
   - C `seg_segformer.py` (optional): SegFormer-B2 clothes fine-tuned with an added dupatta class. Only start after A and B both work end-to-end (Gate 2)
3. `postprocess.py`: remove small blobs, fill holes, resolve overlaps, smooth edges
4. `attributes.py`: LAB k-means dominant colours mapped to names; MobileNet type/pattern classifier (with Grad-CAM) compared against Qwen3-VL zero-shot tags
5. Output: coloured overlay, per-piece crops, one JSON record per outfit
6. `evaluate.py`: per-class IoU, mIoU, pixel accuracy; type accuracy, macro-F1, colour agreement; seconds/image and FPS on Colab T4 and CPU
7. `app/app.py`: Gradio demo (upload + webcam, approach selector, overlay, crops, swatches, JSON). Never store webcam frames

Heavy models run on Google Colab (T4). Reusable code goes in `src/`, not notebooks.

## Data rules

- Images, masks and model weights live in a shared Google Drive folder, never in git (`data/raw/`, `data/masks/`, `*.pt`, `*.pth`, `*.safetensors`, `*.ckpt`, `checkpoints/`, `*.zip`, etc.). Repo keeps only `data/metadata.csv`, `data/splits/*.txt`, and Drive paths in `configs/`.
- Splits are 70/15/15 with no brand appearing in both train and test (brand-aware split, to avoid leakage).
- Every test-set mask is hand-checked so evaluation is not biased toward the VLM that pre-labelled it.
- Fallback if fewer than ~100 photos are labelled by Gate 1: single-garment task on Fashion Product Images (GrabCut vs U2Net-cloth, HOG+SVM vs MobileNet), on branch `feat/fallback`.

## Git workflow

- `main` is protected and must stay demo-ready; changes only via PRs, reviewed and squash-merged by a different teammate.
- Branch prefixes: `feat/`, `data/`, `docs/`, `exp/`, `chore/`, `fix/`. One branch per checklist block, short-lived.
- One checklist task = one commit, using the message given in the checklist. Format `type(scope): what changed`; types `feat`, `fix`, `data`, `docs`, `test`, `exp`, `chore`. Commit history is used as evidence of each member's contributions (graded under team collaboration).
- Clear notebook outputs before committing.
- Phase tags on `main`: `v0.1-setup`, `v0.2-dataset`, `v0.3-pipeline`, `v0.4-eval-demo`, `v1.0-submission`.
