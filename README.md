# Explainable Deepfake Detection for Digital Forensics (Video)

> **Goal** — Test whether AI-enhanced genuine faces get falsely flagged as FAKE
> by deepfake detectors, and whether a dual-stream (original + enhanced) input
> reduces those false positives without hurting fake detection. All predictions
> are explained with Grad-CAM.

---

## Repo layout

```
deepfake_video/
├── configs/            # YAML experiment configs
│   └── default.yaml
├── data/
│   ├── raw/            # data/raw/<dataset>/<real|fake>/<video>.mp4
│   ├── processed/      # cropped & aligned face frames
│   └── enhanced/       # GFPGAN / Real-ESRGAN cached outputs
├── src/
│   ├── data/           # video loading, face detection, splits
│   ├── enhance/        # offline enhancement scripts
│   ├── models/         # model A, B, C definitions
│   ├── train/          # training loop
│   ├── eval/           # metrics, video-level aggregation
│   ├── explain/        # Grad-CAM visualisation
│   └── app/            # FastAPI demo
├── results/            # JSON/CSV metrics, Grad-CAM images
├── tests/              # pytest unit & integration tests
├── requirements.txt
├── configs/default.yaml
├── PROJECT_BRIEF.md
└── README.md
```

## Classes

| Label | Meaning |
|---|---|
| **REAL** | Genuine original face |
| **ENHANCED-REAL** | Genuine face, AI-enhanced (GFPGAN / Real-ESRGAN) |
| **FAKE** | Deepfake (original or enhanced) |

Labels follow **source authenticity**, not enhancement status.
Every class has both original and enhanced views so the model cannot use
"was enhanced" as a shortcut.

## Models

| Variant | Input | Purpose |
|---|---|---|
| **A** | Original face only | Baseline |
| **B** | Enhanced face only | Does enhancement hurt? |
| **C** | Original + Enhanced (dual-stream, feature fusion) | Proposed approach |

All variants share the same backbone (frozen EfficientNet-B0 by default),
splits, and training hyper-parameters.

## Pipeline

1. **Frame sampling** — extract *N* evenly spaced frames per video (default 16)
2. **Face detection** — MTCNN detect → crop → align (shared crop for both streams)
3. **Degradation** *(optional)* — blur / downscale / JPEG at fixed, seeded levels
4. **Enhancement** — run GFPGAN / Real-ESRGAN **offline** and cache to disk
5. **Training** — train models A / B / C with fp16 autocast (≤ 16 batch)
6. **Evaluation** — per-frame → video-level score (mean + top-k mean)
7. **Explainability** — Grad-CAM + per-stream occlusion / ablation

## Hardware

Developed for a laptop **NVIDIA RTX 4060 (8 GB VRAM)**.
All training uses fp16 / autocast, batch ≤ 16, frozen backbones.
Enhancement is **never** run inside the training loop.

## Quick start

```bash
# 1. Create environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Verify GPU
python -c "import torch; print(torch.cuda.get_device_name(0))"

# 3. Place raw data
#    data/raw/faceforensics/<real|fake>/<video>.mp4
#    data/raw/celeb_df/<real|fake>/<video>.mp4

# 4. Run stages (scripts will be added per pipeline step)
```

## Rules

- Split by **video and identity** — no frame from one video appears in two splits.
- All random seeds are fixed; configs and results saved to `results/`.
- Primary metric: **false-positive rate on ENHANCED-REAL** (binary fake vs. not-fake).
- Cross-dataset: train on FaceForensics++, test on Celeb-DF.
- **Never** invent, hardcode, or estimate results.
- Grad-CAM is evidence of *where* the model looked, **not proof** of manipulation.

## License

Academic / research use only.
