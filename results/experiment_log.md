# Video Deepfake Experiment Log (300-Pair Dataset, Validation Only)

All experiments trained on `train` (`10,077` crops) and evaluated on `val` (`2,160` crops / `180` unique videos; `test` split untouched). Early stopping on crop-level validation binary ROC-AUC (`patience=5`, `max_epochs=20`, `batch_size=16`, `backbone_lr=3e-5`, `head_lr=3e-4`, fp16 AMP). Video-level aggregation uses `mean` `P(FAKE)` over each video's crops.

---

## 1. Screening Run (`seed=0`, `results/variant_runs.log` & `results/video_variants_metrics.json`)

| Variant | Models | Crop Val AUC | Video Val AUC | Cal10% Gap (`ER−R`) Crop / Video | Decision & Rationale |
|---|---|---:|---:|---|---|
| **Baseline** | `A`, `B`, `C` | `0.8822` / `0.8606` / `0.8844` | `0.9393` / `0.9165` / `0.9285` | `+0.0361`/`+0.0222`, `+0.0139`/`+0.0222`, `+0.0528`/`+0.0889` | Reference baselines (`A` and `C` carried forward; `B` dropped for lower AUC). |
| **v1** (binary head, BCE) | `A`, `B`, `C` | `0.8747` / `0.8662` / `0.8849` | `0.9360` / `0.9228` / `0.9315` | `+0.0333`/`+0.0889`, `0.0000`/`+0.0444`, `+0.0306`/`+0.0222` | **`v1_C` kept** for 3-seed retrain (AUC ≥ baseline C, smaller gap at crop & video). `v1_A` and `v1_B` dropped (larger video gap). |
| **v2** (3-class + consistency loss `λ=1`) | `A`, `B`, `C` | `0.8532` / `0.8147` / `0.8311` | `0.9184` / `0.8881` / `0.8843` | `+0.0528`/`+0.1111`, `+0.0111`/`-0.0222`, `+0.1444`/`+0.1778` | **Dropped across all models**: validation AUC dropped by `0.029–0.053` (well outside `0.01` tolerance) and `v2_C` increased the FPR gap substantially (`+0.3875` default / `+0.1444` cal). |
| **v3** (Model C: stream dropout `p=0.3`, aux heads `0.3`, `[f_X, f_enh, \|f_X−f_enh\|]`) | `C` only | `0.8915` | `0.9407` | `+0.0417` / `0.0000` | **`v3_C` kept** for 3-seed retrain (highest crop & video AUC, smaller calibrated FPR gap at both levels). |
| **v4** (`v1 + v2`: binary + consistency `λ=1`) | `A`, `B`, `C` | `0.8211` / `0.8017` / `0.8138` | `0.8897` / `0.8750` / `0.8692` | `+0.0194`/`+0.0222`, `-0.0111`/`+0.0222`, `+0.0333`/`+0.0444` | **Dropped across all models**: validation AUC dropped by `0.059–0.071` (far outside `0.01` tolerance). |

---

## 2. Full 3-Seed Retrain with Checkpoints (`seeds 0, 1, 2`)

### Training Times & Checkpoints
- **`baseline A`** (`results/checkpoints/baseline/Model_A_X_seed{0,1,2}.pt`): `380.29s` (ep 19), `421.57s` (ep 16), `384.12s` (ep 13)
- **`baseline C`** (`results/checkpoints/baseline/Model_C_both_seed{0,1,2}.pt`): `644.86s` (ep 15), `658.47s` (ep 17), `614.92s` (ep 14)
- **`v3_C`** (`results/checkpoints/v3/Model_C_both_seed{0,1,2}.pt`): `640.66s` (ep 16), `659.41s` (ep 20), `756.63s` (ep 20)
- **`v1_C`** (`results/checkpoints/v1/Model_C_both_seed{0,1,2}.pt`): `605.37s` (ep 15), `642.85s` (ep 15), `568.05s` (ep 12)

### 3-Seed Validation Summary (`mean ± sd`, ensemble 95% cluster bootstrap CIs by `video`)

| Model | Level | Val AUC (`mean ± sd`) | Cal10% Fake Recall (`mean ± sd`) | Default Gap `ER−R` `[95% CI]` | Cal10% Gap `ER−R` `[95% CI]` |
|---|---|---:|---:|---|---|
| `baseline A` | Crop | `0.8803 ± 0.0031` | `0.6625 ± 0.0120` | `+0.0431 [0.0041, 0.0819]` | `+0.0417 [0.0050, 0.0806]` |
| `baseline A` | Video | `0.9393 ± 0.0017` | `0.8185 ± 0.0231` | `+0.0111 [-0.0465, 0.0682]` | `+0.0889 [0.0101, 0.1512]` |
| `baseline C` | Crop | `0.8848 ± 0.0018` | `0.6824 ± 0.0225` | `+0.0597 [0.0270, 0.0944]` | `+0.0750 [0.0330, 0.1096]` |
| `baseline C` | Video | `0.9301 ± 0.0031` | `0.8111 ± 0.0111` | `+0.0222 [-0.0274, 0.0769]` | `+0.0889 [0.0316, 0.1735]` |
| `v3_C` | Crop | `0.8885 ± 0.0026` | `0.6991 ± 0.0092` | `+0.0333 [0.0056, 0.0612]` | `+0.0472 [0.0155, 0.0782]` |
| `v3_C` | Video | `0.9389 ± 0.0019` | `0.8000 ± 0.0111` | `+0.0222 [-0.0220, 0.0667]` | `+0.0444 [-0.0326, 0.1277]` |
| `v1_C` | Crop | `0.8852 ± 0.0004` | `0.6852 ± 0.0092` | `+0.0278 [0.0057, 0.0500]` | `+0.0472 [0.0112, 0.0728]` |
| `v1_C` | Video | `0.9310 ± 0.0020` | `0.8074 ± 0.0128` | `+0.0222 [-0.0218, 0.0676]` | `+0.0444 [-0.0118, 0.1304]` |

### Decision Rule Outcome
- **Primary design**: baseline C (strict video-level reading of the decision rule). **Pre-declared secondary**: v3_C. **Comparison**: baseline A.
- **Video level (primary)**: Neither `v3_C` (`CalFakeRec=0.8000 < 0.8111`) nor `v1_C` (`CalFakeRec=0.8074 < 0.8111`) satisfies all three criteria simultaneously at the video level (even though both improve video AUC and halve the calibrated FPR gap). Under the strict decision rule, **`baseline C` goes forward** (with **`baseline A`** as comparison).
- **Crop level**: Both `v3_C` and `v1_C` pass all three criteria at crop level (`v3_C` is best with `AUC=0.8885`, `CalFakeRec=0.6991`, `Gap_cal=+0.0472`).
- **Test split**: Evaluated in Section 3 below (`results/test_metrics.json`).

---

## 3. Final Held-Out Test Evaluation (`results/test_metrics.json`)

Evaluated via `python -m src.train.eval_final_test` on the held-out `test` split (`2,160` crops / `180` unique videos; `90` videos per class `REAL`, `ENHANCED-REAL`, `FAKE`; `2,019` crops / `179` videos excluding `low_id`).

### Video-Level Ensemble (`all`)

| Design | `tau` (val 10% FPR) | Video AUC | Video Acc | `FPR(REAL)` (def / cal10%) | `FPR(ENH-REAL)` (def / cal10%) | `Gap ER−R` (def / cal10%) | `FAKE` Recall (cal10%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`baseline_A`** | `0.3604` | `0.9404` | `0.9185` | `0.0111` / `0.0667` | `0.0778` / `0.1667` | `+0.0667` / `+0.1000` | `0.8556` |
| **`baseline_C`** | `0.3189` | `0.9351` | `0.9037` | `0.0111` / `0.0333` | `0.0667` / `0.2333` | `+0.0556` / `+0.2000` | `0.8111` |
| **`v3_C`** | `0.3247` | `0.9348` | `0.9000` | `0.0222` / `0.0667` | `0.1000` / `0.2111` | `+0.0778` / `+0.1444` | `0.8556` |

### Video-Level Per-Seed `mean ± sd` (`all`)

| Design | Val-Cal Fake Recall | Video AUC | `FPR(REAL)` (cal10%) | `FPR(ENH-REAL)` (cal10%) | `Gap ER−R` (cal10%) |
|---|---:|---:|---:|---:|---:|
| **`baseline_A`** | `0.8445 ± 0.0294` | `0.9374 ± 0.0007` | `0.0852 ± 0.0231` | `0.1963 ± 0.0320` | `+0.1111 ± 0.0111` |
| **`baseline_C`** | `0.8222 ± 0.0111` | `0.9319 ± 0.0036` | `0.0296 ± 0.0064` | `0.2259 ± 0.0340` | `+0.1963 ± 0.0279` |
| **`v3_C`** | `0.8444 ± 0.0193` | `0.9309 ± 0.0028` | `0.0926 ± 0.0279` | `0.2037 ± 0.0128` | `+0.1111 ± 0.0294` |

---

## 4. Local Flask Demo Web App (`src/app/`)

- **Config**: `configs/app.yaml` — loads 3-seed ensembles for `baseline_A` (`video_threshold_10pct_fpr: 0.350742`) and `baseline_C` (`video_threshold_10pct_fpr: 0.314847`), matching `results/video_val_predictions_baseline.csv`. Model B is omitted (dropped in screening).
- **Pipeline**: `src/app/pipeline.py` — 8-frame sampling, RetinaFace largest-face crop (`224×224`, JPEG `q=90`), Variant `e` degradation + GFPGANv1.4 enhancement (`weight=0.3`), optional enhancement-sensitivity check, and seed-0 Grad-CAM overlays on the top 3 frames.
- **Verification**: `tests/test_app.py` (`5 passed`) and responsive UI captures in `results/ui/`.
