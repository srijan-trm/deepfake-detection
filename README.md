# Explainable Deepfake Detection for Digital Forensics (Video)

> **Goal** — Test whether AI-enhanced genuine faces get falsely flagged as `FAKE`
> by deepfake detectors, and whether a dual-stream (`X` + `enhance(X)`) input
> reduces those false positives without hurting fake detection. All predictions
> are explained with Grad-CAM.

---

## Repo layout

```
deepfake_video/
├── configs/
│   ├── default.yaml              # Experiment defaults
│   └── app.yaml                  # Local Flask demo app config (Models A & C, thresholds, limits)
├── data/
│   ├── raw/ff_c23/               # FaceForensics++ c23 subset (400 videos)
│   ├── faces/                    # Extracted 224x224 crops + index.csv
│   ├── enhanced/                 # Variant e outputs (deg, enh, enh2, dataset.csv, identity_scores.csv)
│   └── image/                    # 140k Real & Fake Faces image-pipeline source & outputs
├── gfpgan/weights/               # facexlib detection & parsing weights
├── weights/                      # GFPGANv1.4.pth
├── src/
│   ├── data/
│   │   └── extract_faces.py      # Sample 8 frames/video, RetinaFace largest crop -> 224x224
│   ├── enhance/
│   │   ├── degrade_and_enhance.py # Variant e mild deg + 2-pass GFPGAN + ArcFace logging
│   │   ├── compare_variants.py   # 12-crop variant (a)-(e) comparison + ArcFace similarity
│   │   ├── compare_b_e_enh2.py   # Variants b vs e through enh2 + Laplacian sharpness
│   │   └── flag_low_identity.py  # Adds low_id (cos_enh2 < 0.85) + quality stats
│   ├── train/
│   │   ├── train_and_eval_video.py # Train/eval Models A, B, C (3 seeds, crop & video, ablations)
│   │   ├── train_video_variants.py # Ablation variants (v1-v4) & 3-seed retrain with checkpoints
│   │   └── eval_final_test.py    # Final held-out test split evaluation (baseline_A, baseline_C, v3_C)
│   ├── explain/
│   │   └── gradcam.py            # Grad-CAM heatmaps for single-stream & dual-stream models
│   ├── app/
│   │   ├── app.py                # Local Flask demo server (offline, no external network calls)
│   │   ├── pipeline.py           # End-to-end video inference + GFPGAN enhancement check + Grad-CAM
│   │   ├── templates/index.html  # Single-page forensic screening UI
│   │   └── static/               # CSS, JS, bundled fonts, and 2 sample clips
│   └── image_pipeline/           # Image-level prep, GFPGAN, baseline, fine-tuning, Grad-CAM
├── results/                      # Metrics JSONs, checkpoints, experiment_log.md, UI screenshots
├── tests/
│   ├── test_faces_index.py       # Index, image, manifest, and split-leakage pytest suite
│   └── test_app.py               # End-to-end Flask app pytest suite (validation, real/fake, Grad-CAM)
├── manifest.csv                  # Split-safe FF++ c23 subset manifest (train/val/test)
├── SPEC.md                       # Exact variant e video pipeline settings
├── PROJECT_BRIEF.md              # Project brief & constraints
└── README.md
```

---

## Classes

| Label | Source | `X` (primary input) | `enhance(X)` (one extra GFPGAN pass) |
|---|---|---|---|
| **REAL** | Genuine (`REAL`) | Mildly degraded crop (`deg`) | Enhanced crop (`enh`) |
| **ENHANCED-REAL** | Genuine (`REAL`) | GFPGAN-enhanced crop (`enh`) | Double-enhanced crop (`enh2`) |
| **FAKE** | Deepfake (`FAKE`) | Equal mix per video: 50% `deg`, 50% `enh` | `enh` (for `deg` inputs) and `enh2` (for `enh` inputs) |

Labels follow **source authenticity**, not enhancement status. Every class has both `X` and `enhance(X)` views so the model cannot use "was enhanced" as a shortcut.

## Models

| Variant | Input | Purpose |
|---|---|---|
| **A** | `X` only | Baseline |
| **B** | `enhance(X)` only (one extra GFPGAN pass) | Does enhancement hurt? |
| **C** | `X` + `enhance(X)` (dual-stream, feature fusion) | Proposed approach |

All variants share the same backbone (`efficientnet_b0`, last block + head unfrozen), splits (from `manifest.csv`), and training settings (`fp16`, `batch_size=16`, `backbone_lr=3e-5`, `head_lr=3e-4`, early stopping on `val_loss`).

---

## Pipeline & Commands

1. **Extract faces** — 8 evenly spaced frames per video, RetinaFace largest face, `0.25` margin, `224×224` JPEG (`q=90`):
   ```bash
   python -m src.data.extract_faces
   pytest -v tests/test_faces_index.py
   ```
2. **Degrade + 2-pass GFPGAN (Variant `e`)** — mild degradation (`3×3`, `σ=0.75`, `0.75×`, `q=65`) + `GFPGANv1.4` (`has_aligned=False`, `paste_back=True`, `weight=0.3`), logging ArcFace identity cosine (`low_id` if `cos_enh2 < 0.85`):
   ```bash
   python -m src.enhance.degrade_and_enhance
   python -m src.enhance.flag_low_identity
   ```
   *(See [SPEC.md](SPEC.md) for exact parameters.)*
3. **Train & evaluate Models A, B, C** — 3 seeds (`0, 1, 2`), crop-level & video-level metrics, cluster bootstrap by video (`1000` resamples), 10% combined-FPR validation-calibrated threshold, stream ablations, and `low_id` sensitivity analysis:
   ```bash
   python -m src.train.train_and_eval_video
   ```
   Outputs are saved to `results/video_metrics.json`. Variant experiments (`v1`–`v4`) and 3-seed checkpointed retrains are run via `python -m src.train.train_video_variants` (see [results/experiment_log.md](results/experiment_log.md)).
4. **Final held-out test evaluation** — evaluates `baseline_A`, `baseline_C`, and `v3_C` (3-seed ensembles) on the held-out `test` split (`180` unique videos / `2,160` crops):
   ```bash
   python -m src.train.eval_final_test
   ```
   Outputs are saved to `results/test_metrics.json`.
5. **Grad-CAM explainability** — generates attention overlays for single-stream (`A`) and dual-stream (`C`) checkpoints:
   ```bash
   python -m src.explain.gradcam
   ```
6. **Local Flask demo web app** — offline-only video screening UI configured in [configs/app.yaml](configs/app.yaml). Serves 3-seed ensembles for **Model A** (`X` only) and **Model C** (`X` + `enhance(X)`), with an optional enhancement-sensitivity check and Grad-CAM overlays on the top 3 frames (Model B is omitted because it was dropped during validation screening for lower AUC):
   ```bash
   python -m src.app.app
   pytest -v tests/test_app.py
   ```
   Open `http://127.0.0.1:5000` in your browser. Accepts `.mp4`, `.mov`, `.webm`, `.avi` up to `50 MB` and `60 s`.

---

## Held-Out Test Results (Video-Level Ensemble)

Evaluated on the `test` split (`90` videos per class: `REAL`, `ENHANCED-REAL`, `FAKE`; `2,160` crops total) in `results/test_metrics.json`:

| Design | Video AUC | Video Acc | `FPR(REAL)` (def / cal10%) | `FPR(ENH-REAL)` (def / cal10%) | `FAKE` Recall (cal10%) |
|---|---:|---:|---:|---:|---:|
| **`baseline_A`** | `0.9404` | `0.9185` | `0.0111` / `0.0667` | `0.0778` / `0.1667` | `0.8556` |
| **`baseline_C`** | `0.9351` | `0.9037` | `0.0111` / `0.0333` | `0.0667` / `0.2333` | `0.8111` |
| **`v3_C`** | `0.9348` | `0.9000` | `0.0222` / `0.0667` | `0.1000` / `0.2111` | `0.8556` |

*(Full per-seed, crop-level, and `excl_low_id` metrics are in `results/test_metrics.json` and [results/experiment_log.md](results/experiment_log.md).)*

---

## Hardware & Rules

- Developed for an **NVIDIA RTX 4060 (8 GB VRAM)**: `fp16` autocast, `batch_size <= 16`, offline enhancement cached to disk.
- Split strictly by **video and pair/identity** (`manifest.csv` only) — verified by `tests/test_faces_index.py`.
- Primary metric: **false-positive rate on `ENHANCED-REAL`** (binary `FAKE` vs. not-`FAKE`), alongside accuracy, ROC-AUC, and calibrated `FAKE` recall.
- **Never** invent, hardcode, or estimate results.
- Grad-CAM is evidence of *where* the model looked, **not proof** of manipulation.

## License

Academic / research use only.
