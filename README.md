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
│   └── default.yaml              # Experiment defaults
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
│   │   └── train_and_eval_video.py # Train/eval Models A, B, C (3 seeds, crop & video, ablations)
│   └── image_pipeline/           # Image-level prep, GFPGAN, baseline, fine-tuning, Grad-CAM
├── results/                      # Metrics JSONs, contact sheets, and visual comparisons
├── tests/
│   └── test_faces_index.py       # Index, image, manifest, and split-leakage pytest suite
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
   Outputs are saved to `results/video_metrics.json`.

---

## Hardware & Rules

- Developed for an **NVIDIA RTX 4060 (8 GB VRAM)**: `fp16` autocast, `batch_size <= 16`, offline enhancement cached to disk.
- Split strictly by **video and pair/identity** (`manifest.csv` only) — verified by `tests/test_faces_index.py`.
- Primary metric: **false-positive rate on `ENHANCED-REAL`** (binary `FAKE` vs. not-`FAKE`), alongside accuracy, ROC-AUC, and calibrated `FAKE` recall.
- **Never** invent, hardcode, or estimate results.
- Grad-CAM is evidence of *where* the model looked, **not proof** of manipulation.

## License

Academic / research use only.
