# Pakistani Outfit Decomposer: Ordered Task Checklist (git-ready)

Work top to bottom. Each **branch block** is one branch and one pull request. Each **task** is one
commit, with the commit message given in backticks. Each **gate** is a merge check plus a tag on
`main`. Full details are in `01-project-plan.md` (git rules in section 6).

**Due date:** _TBD_  **Proposal approved:** _TBD_  **Repo name:** `libaas-vision`

### The loop for every branch block

```bash
git checkout main && git pull
git checkout -b <branch-name>
# do one task, then:
git add <files> && git commit -m "<message from checklist>"
# repeat for each task in the block, then:
git push -u origin <branch-name>
# open a PR on GitHub -> a teammate reviews -> squash and merge -> delete the branch
```

Tick a box by changing `[ ]` to `[x]`.

---

## Phase 0: Kick-off

**Outside git**
- [ ] 1. Confirm the real submission date with the instructor
- [ ] 2. Get the proposal approved by Amna Iftikhar
- [ ] 3. Agree roles and branch owners (plan section 6.8)
- [ ] 4. Create the GitHub repo, add all 3 members, protect `main` (require 1 PR review)
- [ ] 5. Create the shared Google Drive folder for images, masks and weights
- [ ] 6. Create the CVAT or Roboflow project with classes: background, kameez, shalwar, dupatta, footwear

**Branch `chore/setup`** (directly on `main` for the very first commit, then branches only)
- [x] 7. Folder layout + empty README → `chore: initial repo structure`
- [x] 8. `.gitignore` for data, weights, notebook checkpoints, `.env` → `chore: add gitignore for data and weights`
- [x] 9. `requirements.txt` (OpenCV, PyTorch, transformers, segment-anything, Gradio, scikit-learn) → `chore: add requirements`
- [x] 10. `configs/default.yaml` with classes, Drive paths, model names → `chore: add default config`
- [x] 11. `notebooks/00_colab_setup.ipynb`: clone, mount Drive, install, token from Colab Secrets → `chore: add Colab setup notebook`

**Gate 0:** PR merged, every member can clone and run the setup notebook. Tag **`v0.1-setup`**.

## Phase 1: Dataset

**Branch `data/collection`**
- [ ] 12. Collect 150–300 outfit photos into Drive (not git)
- [ ] 13. `data/metadata.csv`: filename, source, brand, lighting, pose → `data: add image metadata`
- [ ] 14. `data/README.md`: sources, download steps, licensing note → `docs(data): describe sources and licensing`

**Branch `data/labelling`**
- [x] 15. `src/label_assist.py`: Qwen3-VL boxes + SAM masks, exported for CVAT/Roboflow → `feat(data): add VLM+SAM pre-labelling script`
- [ ] 16. Run the 20-photo pilot, save notes in `results/pilot_vlm_sam.md` → `exp(data): pilot VLM+SAM on 20 photos`
- [ ] 17. Label all photos with the teacher on Colab (`python -m src.label_assist`); fix only obvious mistakes in training masks
- [ ] 18. Correct every test-set mask by hand (at least ~40) into `data/masks` on Drive
- [x] 19. `src/export_masks.py`: convert exports to PNG index masks → `feat(data): export masks to PNG index format`

**Branch `data/splits`**
- [x] 20. `src/make_splits.py`: 70/15/15, no brand in both train and test → `feat(data): add brand-aware split script`
- [ ] 21. Commit `data/splits/train.txt`, `val.txt`, `test.txt` → `data: add train/val/test splits`
- [ ] 22. Download Fashion Product Images (small) to Drive, add steps to `data/README.md` → `docs(data): add Fashion Product Images setup`
- [ ] 23. Dataset table (source, size, conditions) in `report/dataset.md` → `docs(report): add dataset description`

**Gate 1:** at least ~100 teacher-labelled photos and ~30+ hand-checked test masks, splits merged. Tag **`v0.2-dataset`**.
If not reached, open `feat/fallback` and switch to the single-garment fallback now.

## Phase 2: Pipeline and approaches

**Branch `feat/preprocess`**
- [x] 24. Resize, bilateral filter, CLAHE on L channel → `feat(preprocess): add resize, bilateral filter and CLAHE`
- [x] 25. Person detection and crop → `feat(preprocess): add person detection and crop`

**Branch `feat/seg-classical`** (Approach A)
- [x] 26. GrabCut from the person box → `feat(seg): add GrabCut from person box`
- [x] 27. Canny + body-proportion upper/lower split → `feat(seg): split upper and lower body with edges and proportions`
- [x] 28. LAB k-means to separate the dupatta, morphological open/close → `feat(seg): separate dupatta with LAB k-means`

**Branch `feat/seg-unet`** (Approach B: our student, built and trained from scratch)
- [x] 29. `src/seg_unet.py`: own U-Net + dataset loader with augmentation → `feat(seg): add U-Net model and data loader`
- [ ] 30. Train from random weights (CE + Dice), weights to Drive; add `segment()` inference → `feat(seg): train U-Net from scratch` _(code in `src/train_unet.py` done; tick after the first real training run on Colab, committing `results/unet_history.csv`)_

**Branch `feat/postprocess`**
- [x] 31. Remove small blobs, fill holes → `feat(post): remove blobs and fill holes`
- [x] 32. Resolve overlaps, smooth edges → `feat(post): resolve overlaps and smooth edges`

**Branch `feat/attributes`**
- [x] 33. Dominant colours per piece (LAB k-means) mapped to names → `feat(attr): extract dominant colours per garment`
- [ ] 34. Own small CNN for type and pattern, trained from scratch on Fashion Product Images, plus HOG + SVM baseline (weights to Drive) → `feat(attr): train garment classifier from scratch` _(code in `src/train_classifier.py` done; tick after the Colab training run, committing `results/classifier.csv`)_
- [x] 35. Qwen3-VL zero-shot type tags for comparison → `feat(attr): add Qwen3-VL zero-shot tags`
- [x] 36. Grad-CAM heatmaps for our CNN (own implementation) → `feat(attr): add Grad-CAM heatmaps`

**Branch `feat/output`**
- [x] 37. Coloured overlay, per-piece crops, JSON record per outfit → `feat(output): add overlay, crops and JSON record`
- [x] 38. `src/pipeline.py` with `run_pipeline(image, approach)` → `feat(pipeline): wire all stages into run_pipeline`
- [x] 39. Smoke test on 5 images for A and B in `tests/test_pipeline.py` → `test(pipeline): add smoke test for approaches A and B`

**Branch `feat/teacher-student`** (Approach C: the VLM teacher; student trains on its labels)
- [x] 40. `src/seg_vlm_sam.py`: Qwen3-VL + SAM teacher, added as approach C in `run_pipeline` → `feat(seg): add Qwen3-VL + SAM teacher as approach C`
- [x] 41. Train the student on teacher labels (hand masks win where they exist) → `feat(seg): train the U-Net student on teacher labels`

**Gate 2:** all approaches run end-to-end on `main` and the student is trained. Tag **`v0.3-pipeline`**.

## Phase 3: Evaluation and demo

**Branch `feat/evaluate`**
- [x] 42. IoU per class, mIoU, pixel accuracy → `feat(eval): add segmentation metrics`
- [x] 43. Type accuracy, macro-F1, colour agreement → `feat(eval): add attribute metrics`
- [x] 44. Timing: seconds per image and FPS → `feat(eval): add speed benchmark`

**Branch `exp/results`**
- [ ] 45. Run every approach on the test set, save `results/segmentation.csv` → `exp: segmentation results on test set`
- [ ] 46. Save `results/attributes.csv` → `exp: attribute results on test set`
- [ ] 47. Save `results/speed.csv` for T4 and CPU → `exp: speed results on T4 and CPU`
- [ ] 48. Failure cases grouped by cause in `results/failures/` → `exp: add failure case analysis`
- [ ] 49. Final choice and justification in `results/final_choice.md` → `docs: justify final approach`

**Branch `feat/app`**
- [x] 50. Gradio app with upload, webcam and approach selector → `feat(app): add Gradio app with upload and webcam`
- [x] 51. Show overlay, crops, colour swatches, JSON, optional face blur toggle → `feat(app): display overlay, crops, colours and JSON`
- [ ] 52. Test on unseen photos; save backup images list in `app/demo_images.md` → `test(app): check demo on unseen photos`
- [ ] 53. Record a backup demo video (Drive, not git)

**Gate 3:** results and app merged, app runs live from `main`. Tag **`v0.4-eval-demo`**.

## Phase 4: Report, submission and viva

**Branch `docs/report`**
- [ ] 54. Title page, introduction, objectives, problem statement → `docs(report): add intro sections`
- [ ] 55. Methodology with pipeline diagram → `docs(report): add methodology`
- [ ] 56. Results and analysis → `docs(report): add results and analysis`
- [ ] 57. Ethical considerations → `docs(report): add ethics section`
- [ ] 58. Conclusion and references → `docs(report): add conclusion and references`
- [ ] 59. Member contributions (each member commits their own paragraph) → `docs(report): add <name> contribution`

**Branch `docs/readme`**
- [ ] 60. README: setup, run each approach, launch demo, dataset details, licensing → `docs: complete README`

**Branch `chore/release`**
- [ ] 61. Pin versions in `requirements.txt` → `chore: pin requirement versions`
- [ ] 62. Fresh Colab run from README only, fix anything broken → `fix: <what broke>`
- [ ] 63. Clean repo (no images, weights or stray files), export report PDF to `report/` → `chore: final cleanup and report PDF`

**Gate 4:** everything merged. Tag **`v1.0-submission`** and submit that tag (zip from GitHub Releases).

**Outside git**
- [ ] 64. Rehearse the live demo twice, including the backup video
- [ ] 65. Viva prep: every member explains every stage and the final choice
- [ ] 66. Submit report, source code, README and dataset details

**Project complete.**
