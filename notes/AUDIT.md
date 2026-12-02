# Codebase Audit (`notes/AUDIT.md`)

Audit conducted prior to implementing the v2 pipeline on branch `v2-pipeline`, after reading all scripts, configs, manifests, tests, and saved results.

---

## 1. Script Inventory (What Each Script Does)

### Root Scripts & Configs
- [`fetch_ff_subset.py`](../fetch_ff_subset.py): Parses `Deepfakes.csv` and `original.csv`, extracts `(a, b)` identity pairs, shuffles with `seed=42`, assigns 70/15/15 splits globally over all 500 pairs, slices `--pairs N` proportionally per split, writes `manifest.csv`, and optionally downloads missing videos from Kaggle `xdxd003/ff-c23`.
- [`test.py`](../test.py): Local Windows-to-WSL helper that copies FF++ c23 videos listed in `manifest.csv` from `/mnt/c/Users/mstra/Downloads/ff23` into `data/raw/ff_c23/` with file-size checks.
- [`configs/default.yaml`](../configs/default.yaml): Early template YAML config (references `mtcnn`, 16 frames/video, `freeze_backbone: true`, `lr: 1e-3`, `app` on port 8000). Not actually read by the implemented training scripts (which hardcode constants).
- [`configs/app.yaml`](../configs/app.yaml): Active config for the Flask demo app (`default_model: A`, 3-seed ensembles for `baseline_A` and `baseline_C`, `video_threshold_10pct_fpr` values `0.350742` / `0.314847`, RetinaFace `conf=0.9`, `margin=0.25`, `crop_jpeg_quality=90`, Variant `e` degrade & GFPGAN settings, `50 MB` / `60 s` limits).
- [`SPEC.md`](../SPEC.md) & [`PROJECT_BRIEF.md`](../PROJECT_BRIEF.md): Design docs for the v1 video pipeline ("Variant e").

### Video Data & Enhancement (`src/data/`, `src/enhance/`)
- [`src/data/extract_faces.py`](../src/data/extract_faces.py): Reads `manifest.csv`, samples 8 evenly spaced frames per video via `cv2.VideoCapture`, detects faces with `facexlib` `retinaface_resnet50` (`conf=0.9`), selects the largest bounding box, crops with `margin=0.25` (fractional bbox width/height, rectangular clamped to image bounds), resizes to `224x224` (`INTER_AREA` down / `INTER_LINEAR` up), and writes JPEG (`q=90`) crops to `data/faces/<split>/<label>/<stem>_f<k>.jpg` plus `data/faces/index.csv`, `face_sizes.csv`, and `skipped.txt`.
- [`src/enhance/degrade_and_enhance.py`](../src/enhance/degrade_and_enhance.py): Reads `data/faces/index.csv` and `manifest.csv`. Applies Variant `e` degradation (`src/image_pipeline/degrade.py`) to each crop -> `data/enhanced/deg/`, runs GFPGANv1.4 (`has_aligned=False, paste_back=True, weight=0.3`) on `deg` -> `enh/`, runs a second GFPGAN pass on `enh` -> `enh2/`, logs ArcFace cosine similarities (`cos_enh`, `cos_enh2`) to `identity_scores.csv`, logs `no_face.txt` and `low_identity.txt` (`< 0.85`), and builds `data/enhanced/dataset.csv` with `low_id`.
- [`src/enhance/compare_variants.py`](../src/enhance/compare_variants.py): Pilot comparison on 12 fixed `REAL` crops testing 5 degradation/GFPGAN configurations `(a)`–`(e)` with ArcFace cosine similarity (`results/enhancement_variants_comparison.png`, `results/enhancement_variants_metrics.json`).
- [`src/enhance/compare_b_e_enh2.py`](../src/enhance/compare_b_e_enh2.py): Compares Variant `b` (`no_deg, has_aligned=True`) vs Variant `e` (`mild_deg, has_aligned=False, weight=0.3`) across 1st and 2nd GFPGAN passes (`enh`, `enh2`) using Laplacian variance sharpness, MAD, and ArcFace cosine (`results/enh2_b_vs_e_sheet.png`, `results/enh2_b_vs_e_metrics.json`).
- [`src/enhance/flag_low_identity.py`](../src/enhance/flag_low_identity.py): Post-processes `data/enhanced/dataset.csv` to add `low_id = (cos_enh2 < 0.85)`, computes sharpness stats per class (`results/dataset_quality_stats.json`), and renders the 12 lowest-identity `enh2` crops (`results/lowest_identity_enh2_12.png`).

### Video Training & Evaluation (`src/train/`)
- [`src/train/train_and_eval_video.py`](../src/train/train_and_eval_video.py): Trains and evaluates video Models `A`, `B`, `C` across seeds `[0, 1, 2]` on `data/enhanced/dataset.csv`. Supports `--variant {baseline, v1, v3}`, `--eval-only`, and `--final` (test split evaluation -> `results/video_metrics.json`). Defines `ModelC_V3`, computes `MAD(X, enhX)` LogisticRegression baseline, crop & video-level metrics, 10% combined-FPR val-calibrated thresholds, cluster bootstrap CIs by `video`, Model C stream ablations (`blank_X_zero`, `blank_enhX_zero`, `swap_X_rand`, `swap_enhX_rand`), and saves `.pt` + `.json` checkpoints under `results/checkpoints/<variant>/`.
- [`src/train/train_video_variants.py`](../src/train/train_video_variants.py): Validation-only screening for training variants `v1` (binary BCE), `v2` (3-class + genuine consistency loss `lambda=1.0`), `v3` (Model C with stream dropout `p=0.3`, aux heads `0.3`, `[f_X, f_enh, |f_X - f_enh|]`), and `v4` (`v1 + v2`). Logs to `results/variant_runs.log`, writes `results/video_variants_metrics.json` and `results/video_variants_val_predictions.csv`.
- [`src/train/eval_final_test.py`](../src/train/eval_final_test.py): Requires `--final`. Loads 3-seed ensembles for `baseline_A`, `baseline_C`, and `v3_C` from `results/checkpoints/`, evaluates on `test` (`all` and `excl_low_id`) with val-calibrated thresholds from sidecar JSONs, runs 1000x cluster bootstrap by `video`, computes paired AUC differences and Model C stream ablations, writes `results/test_metrics.json`, and appends to `results/test_runs.log`.

### Explainability, App, and Tests (`src/explain/`, `src/app/`, `tests/`)
- [`src/explain/gradcam.py`](../src/explain/gradcam.py): Hooks `model.backbone.conv_head` on `baseline` `Model_A_X_seed0.pt` and `Model_C_both_seed0.pt` (note: uses `torch.cat([fx, fe])`, not `ModelC_V3`). Runs trained-vs-random Spearman sanity check (`results/gradcam_sanity_check.png`), generates 3 test Grad-CAM grids (`correct_fake`, `correct_genuine`, `fp_enhanced_real`), and reports central vs border heatmap mass.
- [`src/app/app.py`](../src/app/app.py) & [`src/app/pipeline.py`](../src/app/pipeline.py): Local **Flask** server (`127.0.0.1:5000`, `50 MB` / `60 s` limits) serving 3-seed ensembles of `baseline_A` and `baseline_C`. Samples 8 frames, crops largest RetinaFace face (`margin=0.25`, JPEG `q=90`), applies Variant `e` `degrade` + GFPGANv1.4, optionally runs a 2nd GFPGAN pass (`enhancement_check`), computes seed-0 Grad-CAM overlays on top 3 frames, and renders [`src/app/templates/index.html`](../src/app/templates/index.html).
- [`tests/test_faces_index.py`](../tests/test_faces_index.py): Validates `data/faces/index.csv` schema, 224x224 RGB JPEGs, manifest alignment, no video/pair split leakage, and original-ID matching for fakes.
- [`tests/test_app.py`](../tests/test_app.py): Tests Flask app validation (wrong file type, oversized file, blank no-face video) and end-to-end screening on `original/673.mp4` and `Deepfakes/862_047.mp4`.

### Image Pipeline (`src/image_pipeline/`, preserved untouched)
- `config.py`, `prep_data.py`, `degrade.py`, `enhance.py`, `build_dataset.py`, `baseline_features.py`, `eval_baseline_ci.py`, `finetune.py`, `robustness.py`, `ablation_and_gradcam.py`: Pilot pipeline on a 4,500-row (`1050/225/225` per class) subset of `140k Real & Fake Faces`. Uses heavy degradation `(7,7), sigma=1.5, 0.5x, q=30`, `512x512` `INTER_LANCZOS4` resize with `GFPGANer(..., has_aligned=True)`, frozen-feature LogisticRegression, and fine-tuned `DeepfakeClassifier`. Also houses shared symbols (`DeepfakeClassifier`, `PairDataset`, `CLASSES`, `compute_metrics`, `set_seed`, `degrade`, etc.) imported by v1 video scripts.

---

## 2. Current Definitions: Classes, Models, Variant `e`, and `enh2`

### Classes (v1 `data/enhanced/dataset.csv` and `SPEC.md`)
All models are trained on 3 classes `CLASSES = ["REAL", "ENHANCED-REAL", "FAKE"]` (`FAKE_IDX = 2`):
- **`REAL`**: Source `REAL` crop -> `X = deg`, `enhance(X) = enh`.
- **`ENHANCED-REAL`**: Same source `REAL` crop duplicated as a second row -> `X = enh`, `enhance(X) = enh2`.
- **`FAKE`**: Source `FAKE` crop -> per video, 50% of crops have `X = deg, enhance(X) = enh` and 50% have `X = enh, enhance(X) = enh2`.

*(In `v1` and `v4` variants only, training collapses `REAL` and `ENHANCED-REAL` into a 1-logit BCE target `(y == FAKE_IDX)` and stores `[1-p_fake, 0, p_fake]` at inference.)*

### Models (v1 `DeepfakeClassifier` & `ModelC_V3`)
- **Backbone**: `timm` `efficientnet_b0` (ImageNet pretrained), with all layers frozen **except** `blocks[-1]`, `conv_head`, `bn2`.
- **Model A (`Model_A_X`)**: Single stream on `X` (`1280 -> 256 -> 3`).
- **Model B (`Model_B_enhX`)**: Single stream on `enhance(X)` (`1280 -> 256 -> 3`).
- **Model C (`Model_C_both` / `baseline_C`)**: **Weight-shared** single `efficientnet_b0` backbone run twice on `(X, enhance(X))`, concatenated `[f_X, f_enh]` (`2560 -> 256 -> 3`).
- **Model C v3 (`ModelC_V3`)**: **Weight-shared** single `efficientnet_b0` backbone; fusion `[f_X, f_enh, |f_X - f_enh|]` (`3840 -> 256 -> 3`), auxiliary per-stream heads `aux_head_x` and `aux_head_enh` (loss weight `0.3 * 0.5 * (L_x + L_e)`), and zero-masking stream dropout (`p=0.3`, 15% drop X, 15% drop enh, never both).

### Exact Parameters of Old `"variant e"` and `"enh2"`
From `src/enhance/degrade_and_enhance.py`, `src/enhance/compare_variants.py`, `src/image_pipeline/degrade.py`, and `SPEC.md`:
- **Old `"variant e"` (`e_mild_w03`)**:
  1. **Degradation (`degrade()`)**:
     - Gaussian blur: `blur_ksize = (3, 3)`, `blur_sigma = 0.75`
     - Downscale: `scale_factor = 0.75` (`224 -> 168`, `cv2.INTER_LINEAR`)
     - Upscale: back to `224x224` (`cv2.INTER_LINEAR`)
     - Additive noise: **none**
     - JPEG re-compression in memory: `cv2.IMWRITE_JPEG_QUALITY = 65` (on BGR array via `cv2.imencode('.jpg')` / `cv2.imdecode`)
     - Output saved as PNG in `data/enhanced/deg/<split>/<label>/<crop>.jpg` (note: despite `.jpg` filename extension in `degrade_and_enhance.py`, `cv2.imwrite` wrote JPEG quality default 95 because the source filename ended in `.jpg`!).
  2. **GFPGAN Pass 1 (`enh`)**:
     - Model: `weights/GFPGANv1.4.pth`, `arch="clean"`, `channel_multiplier=2`, `upscale=1`, `bg_upsampler=None`
     - Call: `restorer.enhance(deg_img, has_aligned=False, paste_back=True, weight=0.3)`
     - Input resolution: `224x224` directly (**no** 512x512 pre-resize in `degrade_and_enhance.py`; if `restored_img.shape[:2] != (224, 224)` it resizes with `INTER_LANCZOS4`).
     - Failure handling: if `restored_img is None`, returns `img.copy()` (`deg_img`) and logs to `no_face.txt` (does **not** drop the sample).
- **`"enh2"` (second pass)**:
  - Runs the exact same `enhance_unaligned_face(restorer, enh_img, weight=0.3)` (`GFPGANv1.4`, `has_aligned=False, paste_back=True, weight=0.3`) on the 1st-pass `enh` image (`enh -> enh2`).
  - Used in v1 training/eval as `enhance(X)` for all `ENHANCED-REAL` rows and 50% of `FAKE` rows.

---

## 3. Current Split Sizes

- **`manifest.csv` at git `HEAD` (`5718b4b`)** — 300 pairs (`1,200` videos):
  - `train`: `420 REAL` + `420 FAKE` (`210` pairs)
  - `val`: `90 REAL` + `90 FAKE` (`45` pairs)
  - `test`: `90 REAL` + `90 FAKE` (`45` pairs)
- **`manifest.csv` in current working tree** (expanded pre-session, untracked commit) — 500 pairs (`2,000` videos):
  - `train`: `700 REAL` + `700 FAKE` (`350` pairs)
  - `val`: `150 REAL` + `150 FAKE` (`75` pairs)
  - `test`: `150 REAL` + `150 FAKE` (`75` pairs)
- **`manifest_100pairs.csv`** — 100 pairs (`400` videos): `train 140/140`, `val 30/30`, `test 30/30`.
- **`data/faces/index.csv`** (from the 300-pair run) — `9,597` crops (`3,360 REAL / 3,357 FAKE` train; `720 / 720` val; `720 / 720` test).
- **`data/enhanced/dataset.csv`** (from the 300-pair run) — `14,397` rows:
  - `train`: `3,360 REAL`, `3,360 ENHANCED-REAL`, `3,357 FAKE` (`10,077` total)
  - `val`: `720 REAL`, `720 ENHANCED-REAL`, `720 FAKE` (`2,160` total)
  - `test`: `720 REAL`, `720 ENHANCED-REAL`, `720 FAKE` (`2,160` total)
- **`data/image/outputs/dataset.csv`** (140k image pilot) — `4,500` rows: `train 1,050/1,050/1,050`, `valid 225/225/225`, `test 225/225/225`.
- **Raw FF++ c23 videos on disk (`data/raw/ff_c23/`)**: `1,000` `original/*.mp4` + `1,000` `Deepfakes/*.mp4` (`500` disjoint `(a, b)` pairs).

---

## 4. Differences Between Existing Code and v2 Spec

| Area | Existing v1 Code | v2 Spec Requirement |
|---|---|---|
| **Dataset & Splits** | Used 300-pair subset; did not validate video readability or drop corrupt pairs (`original/433.mp4`); test split was evaluated (`results/test_metrics.json`, `results/test_runs.log`). | Use all available FF++ c23 Original + Deepfakes videos (~500 pairs); validate every video with `cv2`, log corrupt files to `data/v2/bad_videos.txt`, drop whole pair if any member fails; create a **fresh** split via union-find (70/15/15) into `data/v2/splits.json` and `manifest_v2.csv`. |
| **Canonical Sample Pipeline & `u` Flag** | No upstream beautification `U(x)`. Fabricated `ENHANCED-REAL` by setting `X=enh, enhance(X)=enh2` (duplicating every real crop and giving `REAL` vs `ENHANCED-REAL` different GFPGAN pass counts). | `x -> x' = U(x) if u=1 else x -> d = D(x', severity) -> e = E(d)`. `u ~ Bernoulli(0.3)` applied equally to REAL and FAKE in train (`u=0` across 4 severities + `u=1` at mild + `enh2` on val/test). |
| **Labels & Task** | 3-class primary (`REAL`, `ENHANCED-REAL`, `FAKE`), except `v1`/`v4` binary ablations. | Binary `y` (`0=real, 1=fake`) is primary; 3-class (`REAL`, `ENHANCED-REAL`, `FAKE`) is strictly auxiliary (loss weight `0.3`). |
| **Face Cropping & Cache Format** | 8 frames/video across all splits; `margin=0.25` rectangular bbox; `INTER_AREA`/`INTER_LINEAR`; saved as `.jpg` (`q=90`). | 12 crops/train video, 8 crops/val+test video; square crop with `margin=1.3`; resize `224` (`INTER_AREA`); cached as lossless **PNG** in uint8 RGB with identical encoder settings for `d` and `e`. |
| **Degradation `D`** | Fixed `variant e` (`(3,3)`, `sigma=0.75`, `scale=0.75`, `INTER_LINEAR`, `q=65`, no noise, unseeded/no parameter logging). | Order `blur -> downscale (random interp) -> upscale (bicubic) -> Gaussian noise -> JPEG (RGB->BGR->RGB)`; 4 severities (`none`, `mild`, `medium`, `strong`); deterministic per `(video_id, crop_idx, variant)` seed; per-sample JSON param logging. *(Note: for `mild`, old `variant e` has no noise and fixed `scale=0.75`, `q=65`, `sigma=0.75`; see Phase 2 note.)* |
| **Enhancement `E(d)` & Failure Handling** | Passed `224x224` directly to GFPGAN (`no_face` happened or wasn't dropped: substituted `img.copy()` on `None`), fp32, `INTER_LANCZOS4` resize back. | Resize `d` to `512x512` (bicubic) before GFPGAN (default full-strength restoration (`weight` is ignored by v1.4), `aligned=False, paste_back=True`), resize back to `224` (`INTER_AREA`), fp16, batch 1; **drop** any failed sample (`enh_ok=False`), never substitute `d`; stop if real vs fake failure rate differs by `> 2 pp`. |
| **Upstream Enhancer `U(x)`** | Not present. | GFPGAN (default full-strength restoration (`weight` is ignored by v1.4), nominal `w ~ U[0.3, 1.0]` logged, p=0.7) or Real-ESRGAN x2 + bicubic resize to `224` (p=0.3). Note: `realesrgan` is **not installed** in `.venv`; per spec, record this and use GFPGAN consistently if unavailable rather than silently substituting. |
| **`enh2` Role** | Used in training & primary test for `ENHANCED-REAL` and 50% of `FAKE`. | Val/test robustness variant only (`e2 = E(E(d))`), cached separately (`path_e2`, `enh2_ok`), never used for training. |
| **Single Source of Truth** | Logic duplicated across `src/image_pipeline/`, `src/enhance/`, `src/train/`, `src/app/`. | `src/pairs.py` is the single source of truth imported by cache building, training, eval, Grad-CAM, and web app. |
| **Dataset & Augmentations** | `PairDataset` used eval transforms (`is_training=False`) during training, no paired geometric/colour augmentation, no group-balanced sampler. | `PairDataset` returns `(d, e, r, y, class3, group, severity)`; paired augmentation applies identical geometric/colour params across `(d, e, r)`; group-balanced sampler across 4 `(real/fake x u)` groups. |
| **Model Architectures** | Weight-shared `efficientnet_b0` in Model C (`[f_x, f_e]` or `[f_x, f_e, |f_x-f_e|]`), zero-mask stream dropout `p=0.3`, single 3-class (or 1-class) head, only last block unfrozen. | Separate encoders by default for C (`--share-encoder` ablation); fusion variants `late`, `resid`, `early`; stream dropout `p=0.15` with learned replacement token; aux heads `0.3*(L_d+L_e)`; binary + aux 3-class outputs; parameter counts/FLOPs/latency reported. |
| **Training Recipe** | `backbone_lr=3e-5`, `head_lr=3e-4`, `wd=1e-4`, no warmup, no EMA, no grad clip, no label smoothing, `patience=5` on crop val AUC. | `backbone_lr=1e-4`, `head_lr=1e-3`, `wd=1e-2`, 1-epoch warmup + cosine, EMA, grad clip `1.0`, BCE label smoothing `0.05`, `patience=4` on **video-level** val AUC, `channels_last`, `num_workers ~6`. |
| **Evaluation & Test Lock** | Crop->video `mean` only; 10%-FPR val threshold; bootstrap by `video` (1000x); `eval_final_test.py` could be re-run freely. | `mean` vs `top-4 mean` and `EER`/`Youden` threshold chosen on val; 2000x bootstrap by **PAIR**; AP/EER/FPR@TPR95/TPR@FPR1%, severity sweep, stream-reliance test, cross-dataset; external test lock in `eval_final.py` refusing re-runs without `--force`. |
| **Explainability & Web App** | 4-example grids in `results/`; **Flask** app (`src/app/app.py`, port 5000, 50 MB) applying `mild` degradation before scoring. | 20 examples each of TP/TN/FP/FN + `u=1` real FPs in `runs/v2/figs/`; **FastAPI** app (`app/main.py`, 100 MB limit, severity `"none"` + `E(d)`, 3-seed Model C ensemble). |
