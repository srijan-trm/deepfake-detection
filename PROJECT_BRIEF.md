# Explainable Deepfake Detection for Digital Forensics (video)

## Goal
Test whether AI-enhanced genuine faces get flagged FAKE by detectors, and whether
an original+enhanced paired input reduces those false positives without hurting
fake detection. Explain predictions with Grad-CAM. Input is VIDEO, analysed
frame by frame, then aggregated per video.

## Hardware limits (strict)
Laptop RTX 4060 (8 GB VRAM). Use fp16/autocast, batch size <= 16, frozen
backbones first. Run enhancers OFFLINE once and cache outputs to disk.
Never run enhancement inside the training loop.

## Classes
REAL (genuine, degraded crop), ENHANCED-REAL (genuine, GFPGAN-enhanced crop),
FAKE (fake source, equal mix of degraded and enhanced crops).
Labels follow SOURCE authenticity, not enhancement.
For every class, `X` is the class input above and `enhance(X)` is one extra
GFPGAN pass (`deg` -> `enh`, `enh` -> `enh2`), so every class has both `X` and
`enhance(X)` views and the model cannot use "was enhanced" as a shortcut.

## Models (same splits, same training settings)
- A: `X` only (baseline)
- B: `enhance(X)` only (one extra GFPGAN pass)
- C: `X` + `enhance(X)` pair, two streams, feature fusion (proposed)
Start simple: frozen pretrained CNN (EfficientNet or Xception) -> features ->
small trainable head. Fine-tuning is a later option.

## Pipeline
1. Video -> sample N frames per video (default 16, evenly spaced)
2. Face detect, crop, align (one shared crop for both streams)
3. Mild degradation: blur `(3,3)` `σ=0.75`, `0.75x` downscale, JPEG `q=65` (seeded)
4. Enhance with GFPGANv1.4 offline (`has_aligned=False`, `paste_back=True`, `weight=0.3`): `deg` -> `enh`, `enh` -> `enh2`, cache to disk
5. Extract features, train A/B/C
6. Video-level score = mean (and top-k mean) of frame probabilities
7. Evaluate + Grad-CAM + occlusion/ablation of each stream

## Rules
- Split by VIDEO and IDENTITY. No frame from one video in two splits.
- Fix random seeds. Save configs and every result to /results as JSON/CSV.
- Primary metric: false-positive rate on ENHANCED-REAL (treat as binary
  fake vs not-fake). Also accuracy, precision, recall, F1, ROC-AUC.
- Cross-dataset: train on FaceForensics++, test on Celeb-DF.
- NEVER invent, hardcode or estimate results. If a run was not executed,
  say so. If data is missing, stop and tell me instead of using fake data.
- Grad-CAM is evidence of where the model looked, not proof of manipulation.
  Say this in the UI.
- Keep code simple and readable: one script per stage, config in YAML.

## Repo layout
configs/ data/ src/{data,enhance,models,train,eval,explain,app}/ results/ tests/
Expected data layout: data/raw/<dataset>/<real|fake>/<video>.mp4

## Demo (last)
Flask/FastAPI app: upload a video -> per-video verdict, confidence, a few
Grad-CAM frames, processing time.