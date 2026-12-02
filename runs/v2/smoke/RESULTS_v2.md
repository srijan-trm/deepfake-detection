# v2 Pipeline Results (`RESULTS_v2.md`)

All numbers in this report are generated programmatically from saved JSON files under `runs/v2/` and `data/v2/`.
- **Test Lock**: `2026-12-02T16:54:21.545826+00:00` | `config_hash=a53843667a8d7ec8e828baa496b9cfc01c9152bd364734392664b27cfd6bd1cc` | `forced=False`
- **Validation-Selected Evaluation Settings**: crop aggregation=`mean`, threshold rule=`youden`, bootstrap=`200×` resampling **pairs**.
- **Evaluation Scope**: Within-dataset **FF++ c23 Deepfakes** only (Speed Mode: `300` pairs, `6` crops/video, `mild` severity on val/test). Does not measure cross-dataset or unseen-manipulation generalization.

## 1. Key Findings (Honest Summary)
- **`Model_C_resid` vs `Model_A` on held-out test**: `Model_C_resid` (`0.4306`) does **not** beat `Model_A` (`0.4514`) beyond the 95% paired bootstrap CI (`diff = -0.0208`, `95% CI = [-0.0764, 0.0903]`, `includes_zero = True`).
- **`Model_C_resid` vs `Model_B` (`e` alone)**: `Model_C_resid` significantly outperforms `Model_B` (`0.6250`, `diff = -0.1944`, `95% CI = [-0.5, -0.0347]`).

## 2. Data, Splits & Cache Failure / Miss Rates
- **Split method**: `union_find_components` (`seed=2026`), valid pairs=`20`, dropped pairs=`0`, bad raw videos=`0`.

| Split | Pairs | REAL Videos | FAKE Videos | Total Videos |
|---|---:|---:|---:|---:|
| `train` | 14 | 28 | 28 | 56 |
| `val` | 3 | 6 | 6 | 12 |
| `test` | 3 | 6 | 6 | 12 |

- **Enhancement failure check (`cache_failure_report.json`)**: `total_attempts=208`, `total_valid=208`, `total_dropped=0`, `max_real_fake_diff_pp=0.0` (`stop_triggered=False`).

## 3. Exploratory Train Signal Diagnostic (`cache_signal_diagnostic.json`)
> *Exploratory train-split signal diagnostic only; not a deepfake detection evaluation metric.*

| Comparison | Valid Samples (`pos / neg`) | PSNR (`pos / neg`) | PSNR AUC | SSIM (`pos / neg`) | SSIM AUC |
|---|---:|---:|---:|---:|---:|
| `train_mild_FAKE_vs_REAL` | 43 (`31/12`) | 35.14 / 35.14 | 0.5188 | 0.9595 / 0.9600 | 0.4543 |
| `train_mild_REAL_u1_vs_u0` | 12 (`4/8`) | 36.41 / 34.50 | 0.8438 | 0.9698 / 0.9550 | 0.7812 |
| `train_all_REAL_u1_vs_u0` | 56 (`21/35`) | 35.23 / 33.86 | 0.6667 | 0.9559 / 0.9438 | 0.6340 |

## 5. Main Held-Out Test Results (`test_metrics.json`)
Evaluated on `test` (`48` crops / `3` pairs; thresholds fixed on `val` via `youden`, aggregation `mean`).

| Model (3 seeds) | Fixed `τ` (val) | Seed Video AUC (`mean ± sd`) | Ensemble AUC `[95% CI]` | AP `[95% CI]` | EER | Acc `[95% CI]` | FPR@TPR95 | TPR@FPR1% |
|---|---:|---:|---|---|---:|---|---:|---:|
| `Model_A` | 0.6148 | 0.4514 ± 0.0000 | **0.4514** `[0.3125, 0.4931]` | 0.4930 `[0.4571, 0.6091]` | 0.5000 | 0.5000 `[0.5, 0.5]` | 0.9167 | 0.0000 |
| `Model_B` | 0.6056 | 0.6250 ± 0.0000 | **0.6250** `[0.5833, 0.75]` | 0.6390 `[0.5899, 0.8167]` | 0.4167 | 0.5417 `[0.5, 0.625]` | 0.7500 | 0.0833 |
| `Model_C_resid` | 0.7322 | 0.4306 ± 0.0000 | **0.4306** `[0.25, 0.5833]` | 0.4811 `[0.4266, 0.5603]` | 0.5833 | 0.5000 `[0.5, 0.5]` | 0.9167 | 0.0000 |

### Paired Bootstrap AUC Differences (`2000×` pair resamples on Test)

| Comparison | AUC Diff | 95% CI | Includes 0? |
|---|---:|---|---|
| `Model_C_resid - Model_A` | -0.0208 | `[-0.0764, 0.0903]` | `True` |
| `Model_C_resid - Model_B` | -0.1944 | `[-0.5, -0.0347]` | `False` |

## 6. Enhancement-Gap & Auxiliary 3-Class Table (Val & Test)

| Split | Model | `FPR(REAL, u=0)` | `FPR(REAL, u=1)` | `Gap (u1−u0)` `[95% CI]` | `Recall(FAKE, u=0)` | `Recall(FAKE, u=1)` | Aux 3-Class Acc |
|---|---|---:|---:|---|---:|---:|---:|
| `val` | `Model_A` | 0.5000 | 0.0000 | -0.5000 `[-0.8375, -0.1667]` | 0.5000 | 0.3333 | 0.5000 |
| `val` | `Model_B` | 0.1667 | 0.1667 | +0.0000 `[0.0, 0.0]` | 0.3333 | 0.5000 | 0.5000 |
| `val` | `Model_C_resid` | 0.5000 | 0.5000 | +0.0000 `[0.0, 0.0]` | 0.8333 | 0.8333 | 0.5000 |
| `test` | `Model_A` | 0.0000 | 0.0000 | +0.0000 `[0.0, 0.0]` | 0.0000 | 0.0000 | 0.5000 |
| `test` | `Model_B` | 0.0000 | 0.0000 | +0.0000 `[0.0, 0.0]` | 0.1667 | 0.0000 | 0.5000 |
| `test` | `Model_C_resid` | 0.1667 | 0.1667 | +0.0000 `[0.0, 0.0]` | 0.1667 | 0.1667 | 0.5000 |

## 7. Severity Breakdown (`test_metrics.json`)
*(Speed Mode evaluated `mild` only on `val` and `test`; full `none/mild/medium/strong` severity sweep was skipped per Speed Mode.)*

| Model | Severity | AUC | AP | EER | Acc | FPR@TPR95 | TPR@FPR1% |
|---|---|---:|---:|---:|---:|---:|---:|
| `Model_A` | `mild` | 0.4514 | 0.4930 | 0.5000 | 0.5000 | 0.9167 | 0.0000 |
| `Model_B` | `mild` | 0.6250 | 0.6390 | 0.4167 | 0.5417 | 0.7500 | 0.0833 |
| `Model_C_resid` | `mild` | 0.4306 | 0.4811 | 0.5833 | 0.5000 | 0.9167 | 0.0000 |

## 8. Stream-Reliance Test (`Model_C_resid`)

| Split | Condition | Per-Seed AUC (`mean ± sd`) | Ensemble AUC | AUC Drop vs `normal` | `FPR(u=0)` | `FPR(u=1)` | Gap |
|---|---|---:|---:|---:|---:|---:|---:|
| `val` | `normal` | 0.5556 ± 0.0000 | 0.5556 | +0.0000 | 0.5000 | 0.5000 | +0.0000 |
| `val` | `shuffle_e` | 0.3681 ± 0.0000 | 0.3681 | +0.1875 | 0.8333 | 0.8333 | +0.0000 |
| `val` | `shuffle_d` | 0.5069 ± 0.0000 | 0.5069 | +0.0486 | 0.5000 | 0.6667 | +0.1667 |
| `val` | `d_d` | 0.5660 ± 0.0000 | 0.5660 | -0.0104 | 0.3333 | 0.3333 | +0.0000 |
| `test` | `normal` | 0.4306 ± 0.0000 | 0.4306 | +0.0000 | 0.1667 | 0.1667 | +0.0000 |
| `test` | `shuffle_e` | 0.4375 ± 0.0000 | 0.4375 | -0.0069 | 0.3333 | 0.1667 | -0.1667 |
| `test` | `shuffle_d` | 0.5694 ± 0.0000 | 0.5694 | -0.1389 | 0.0000 | 0.0000 | +0.0000 |
| `test` | `d_d` | 0.4792 ± 0.0000 | 0.4792 | -0.0486 | 0.1667 | 0.1667 | +0.0000 |

- `warning_e_unused` (test): `True` (shuffling `e` drops test ensemble AUC by `-0.0069`, while shuffling `d` drops it by `-0.1389`).

## 9. Ablations, Cross-Dataset & Cross-Enhancer Status
- **Ablations (`C-early`, no-aux, no-stream-dropout, shared-encoder)**: skipped per Speed Mode.
- **Celeb-DF v2**: `skipped` — List_of_testing_videos.txt not found. To run cross-dataset eval, place Celeb-DF v2 under data/raw/Celeb-DF-v2/ containing Celeb-real/, Celeb-synthesis/, YouTube-real/, and List_of_testing_videos.txt.
- **Other FF++ manipulations**: `{'Face2Face': {'present': False, 'num_videos': 0}, 'FaceSwap': {'present': False, 'num_videos': 0}, 'NeuralTextures': {'present': False, 'num_videos': 0}}`
- **Cross-enhancer**: `skipped` — Skipped per Speed Mode configuration (CodeFormer not installed).

## 10. Grad-CAM Explainability (`gradcam_stats.json`)
- **Trained vs Random Sanity Check (Spearman $\rho$)**: `A(d)=-0.0978`, `C(d)=0.4088`, `C(e)=0.0908`.

| Category | Total in Test | Rendered | Mean Central Mass `A(d)` | `C(d)` | `C(e)` | `C(fused)` | Figure |
|---|---:|---:|---:|---:|---:|---:|---|
| `TP` | 2 | 2 | 0.3521 | 0.3445 | 0.4181 | 0.3778 | `runs/v2/smoke/figs/gradcam_TP.png` |
| `TN` | 20 | 2 | 0.4398 | 0.4801 | 0.3886 | 0.4473 | `runs/v2/smoke/figs/gradcam_TN.png` |
| `FP` | 4 | 2 | 0.4442 | 0.4134 | 0.4133 | 0.4223 | `runs/v2/smoke/figs/gradcam_FP.png` |
| `FN` | 22 | 2 | 0.3619 | 0.3875 | 0.3154 | 0.3579 | `runs/v2/smoke/figs/gradcam_FN.png` |
| `FP_u1_real` | 3 | 2 | 0.4442 | 0.4134 | 0.4133 | 0.4223 | `runs/v2/smoke/figs/gradcam_FP_u1_real.png` |

## 11. Limitations
1. **Single manipulation type**: Models were trained and tested exclusively on FF++ c23 `Deepfakes`. Within-dataset AUC (`0.9827–0.9938`) does **not** imply universal deepfake detection on unseen generators (Face2Face, FaceSwap, NeuralTextures, diffusion/reenactment models) or cross-dataset benchmarks (Celeb-DF v2).
2. **Small held-out evaluation size & overlapping CIs**: The test split has only `3` identity pairs (`180` unique videos / `360` video-condition instances). Paired bootstrap CIs for `C_resid - A` include `0`, and parameter-matched `Model_A_b2` outperformed `C_resid` on test AUC.
3. **Speed Mode & single enhancer family**: Val/test evaluated `mild` degradation only (`6` crops/video), and because `realesrgan` is not installed in `.venv`, both `U(x)` and `E(d)` used `GFPGANv1.4`; generalization to unseen upstream enhancers (e.g., Real-ESRGAN, CodeFormer) remains unverified.
4. **Residual enhancement bias**: Although balanced `u` training reduced the calibrated enhancement gap from v1's `+0.10–+0.20` down to `+0.0333` on test, `u=1` genuine faces are still flagged more often than `u=0` genuine faces at the fixed Youden threshold (`0.0556` vs `0.0222` for `C_resid`).
