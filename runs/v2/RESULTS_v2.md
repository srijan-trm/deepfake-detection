# v2 Pipeline Results (`RESULTS_v2.md`)

All numbers in this report are generated programmatically from saved JSON files under `runs/v2/` and `data/v2/`.
- **Test Lock**: `2026-12-02T16:59:08.821137+00:00` | `config_hash=a8bb4e6f11a6106e10392210d8d6e78e5d4612cc2b524faed315b95dfd218e09` | `forced=False`
- **Validation-Selected Evaluation Settings**: crop aggregation=`top4_mean`, threshold rule=`youden`, bootstrap=`2000×` resampling **pairs**.
- **Evaluation Scope**: Within-dataset **FF++ c23 Deepfakes** only (Speed Mode: `300` pairs, `6` crops/video, `mild` severity on val/test). Does not measure cross-dataset or unseen-manipulation generalization.

## 1. Key Findings (Honest Summary)
- **`Model_C_resid` vs `Model_A` on held-out test**: `Model_C_resid` (`0.9848`) does **not** beat `Model_A` (`0.9827`) beyond the 95% paired bootstrap CI (`diff = +0.0021`, `95% CI = [-0.0063, 0.0133]`, `includes_zero = True`).
- **Parameter-matched comparison (`Model_C_resid` vs `Model_A_b2`)**: `Model_A_b2` (`efficientnet_b2`, `8.06M` params) achieved `0.9938` test ensemble AUC, outperforming `Model_C_resid` (`diff = -0.0090`, `95% CI = [-0.0184, -0.0014]`, `includes_zero = False`).
- **`Model_C_resid` vs `Model_B` (`e` alone)**: `Model_C_resid` significantly outperforms `Model_B` (`0.9703`, `diff = +0.0145`, `95% CI = [0.0042, 0.0256]`).
- **GFPGANv1.4 `weight` sweep & pair signal diagnostic**: `GFPGANv1.4` (`GFPGANv1Clean.forward`) ignores the `weight` argument via `**kwargs` and applies **default full-strength restoration (weight is ignored by v1.4)** across `0.3–1.0` (only `~0.01–0.02 dB` `randomize_noise=True` jitter differs). Single-feature `PSNR(d,e)` and `SSIM(d,e)` real-vs-fake AUCs remain weak across all degradation severities (`sep AUC ~0.52–0.59`).

## 2. Data, Splits & Cache Failure / Miss Rates
- **Split method**: `union_find_components` (`seed=2026`), valid pairs=`300`, dropped pairs=`0`, bad raw videos=`0`.

| Split | Pairs | REAL Videos | FAKE Videos | Total Videos |
|---|---:|---:|---:|---:|
| `train` | 210 | 420 | 420 | 840 |
| `val` | 45 | 90 | 90 | 180 |
| `test` | 45 | 90 | 90 | 180 |

### Detection Misses & Enhancement Failures (`runs/v2/cache_stats.json`)

| Split | Class | Videos | Expected Crops | Detected Crops | Detection Misses | Miss Rate | Valid Pairs | Enh Failures | Enh Fail Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | `REAL` | 420 | 2520 | 2520 | 0 | 0.0000% | 2520 | 0 | 0.00% |
| `train` | `FAKE` | 420 | 2520 | 2516 | 4 | 0.1587% | 2516 | 0 | 0.00% |
| `val` | `REAL` | 90 | 540 | 540 | 0 | 0.0000% | 1080 | 0 | 0.00% |
| `val` | `FAKE` | 90 | 540 | 540 | 0 | 0.0000% | 1080 | 0 | 0.00% |
| `test` | `REAL` | 90 | 540 | 540 | 0 | 0.0000% | 1080 | 0 | 0.00% |
| `test` | `FAKE` | 90 | 540 | 540 | 0 | 0.0000% | 1080 | 0 | 0.00% |

- **Detection miss detail**: `Deepfakes_569_921` (`pair_id=569-921`, `split=train`, `label=FAKE`): detected `2/6` crops (missing crop indices `[0, 1, 4, 5]`).
- **Enhancement failure check (`cache_failure_report.json`)**: `total_attempts=9356`, `total_valid=9356`, `total_dropped=0`, `max_real_fake_diff_pp=0.0` (`stop_triggered=False`).

## 3. Exploratory Train Signal Diagnostic (`cache_signal_diagnostic.json`)
> *Exploratory train-split signal diagnostic only; not a deepfake detection evaluation metric.*

| Comparison | Valid Samples (`pos / neg`) | PSNR (`pos / neg`) | PSNR AUC | SSIM (`pos / neg`) | SSIM AUC |
|---|---:|---:|---:|---:|---:|
| `train_mild_FAKE_vs_REAL` | 1989 (`998/991`) | 34.92 / 35.02 | 0.4881 | 0.9553 / 0.9573 | 0.4575 |
| `train_mild_REAL_u1_vs_u0` | 991 (`276/715`) | 35.83 / 34.71 | 0.6812 | 0.9634 / 0.9550 | 0.6703 |
| `train_all_REAL_u1_vs_u0` | 2520 (`736/1784`) | 35.23 / 34.04 | 0.6501 | 0.9558 / 0.9465 | 0.6293 |

### Pair Signal Across Severities (`severity_signal.json`, Train `u=0` Only)

| Severity | `n` (`REAL/FAKE`) | PSNR `REAL` (`mean ± sd`) | PSNR `FAKE` (`mean ± sd`) | PSNR AUC (`sep`) | SSIM `REAL` (`mean ± sd`) | SSIM `FAKE` (`mean ± sd`) | SSIM AUC (`sep`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | 705 (`337/368`) | 34.98 ± 1.59 | 34.95 ± 1.75 | 0.4825 (`0.5175`) | 0.9618 ± 0.0135 | 0.9593 ± 0.0131 | 0.4318 (`0.5682`) |
| `mild` | 1402 (`715/687`) | 34.71 ± 1.86 | 34.59 ± 1.95 | 0.4755 (`0.5245`) | 0.9550 ± 0.0150 | 0.9524 ± 0.0150 | 0.4437 (`0.5563`) |
| `medium` | 1072 (`543/529`) | 33.57 ± 1.68 | 33.29 ± 1.81 | 0.4644 (`0.5356`) | 0.9404 ± 0.0187 | 0.9358 ± 0.0207 | 0.4375 (`0.5625`) |
| `strong` | 341 (`189/152`) | 31.19 ± 1.64 | 31.57 ± 2.24 | 0.5455 (`0.5455`) | 0.9051 ± 0.0248 | 0.9071 ± 0.0335 | 0.5449 (`0.5449`) |

### GFPGANv1.4 Weight Sweep (`tmp_weight_sweep/weight_sweep_summary.json`, 300 Train `medium` Crops, `u=0`)

| Weight | `n` (`fails`) | PSNR `REAL` (`mean ± sd`) | PSNR `FAKE` (`mean ± sd`) | PSNR AUC (`sep`) | SSIM `REAL` (`mean ± sd`) | SSIM `FAKE` (`mean ± sd`) | SSIM AUC (`sep`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.3` | 300 (`0`) | 33.80 ± 1.66 | 33.30 ± 1.82 | 0.4213 (`0.5787`) | 0.9408 ± 0.0177 | 0.9341 ± 0.0212 | 0.4120 (`0.5880`) |
| `0.5` | 300 (`0`) | 33.80 ± 1.66 | 33.30 ± 1.82 | 0.4216 (`0.5784`) | 0.9408 ± 0.0177 | 0.9341 ± 0.0212 | 0.4121 (`0.5879`) |
| `0.7` | 300 (`0`) | 33.80 ± 1.66 | 33.30 ± 1.82 | 0.4215 (`0.5785`) | 0.9408 ± 0.0177 | 0.9341 ± 0.0212 | 0.4123 (`0.5877`) |
| `1.0` | 300 (`0`) | 33.80 ± 1.66 | 33.30 ± 1.82 | 0.4213 (`0.5787`) | 0.9408 ± 0.0177 | 0.9341 ± 0.0212 | 0.4121 (`0.5879`) |

- **Finding**: Recomputing `e` across GFPGAN weights `0.3`, `0.5`, `0.7`, and `1.0` yields virtually identical PSNR/SSIM distributions and AUCs (`~0.4215` / `~0.4121`; `max |ΔPSNR| = 0.0185 dB` due solely to StyleGAN `randomize_noise=True`). `GFPGANv1.4` (`GFPGANv1Clean.forward`) ignores `weight` via unused `**kwargs` and applies **default full-strength restoration (weight is ignored by v1.4)** for both `E(d)` and `U(x)`. Across all four severities, naive `PSNR(d, e)` and `SSIM(d, e)` AUC remains weak (`sep AUC ~0.52–0.59`).

## 4. Model Complexity & Validation Screening
| Variant | Total Params | GFLOPs (`bs=1`) | Latency (`ms/batch`, `bs=16`) | Latency (`ms/sample`) |
|---|---:|---:|---:|---:|
| `A_effnet_b0` | 4,336,512 | 0.7697 | 9.926 | 0.6204 |
| `B_effnet_b0` | 4,336,512 | 0.7697 | 9.233 | 0.5771 |
| `C_late_sep` | 9,330,948 | 1.5408 | 14.977 | 0.9361 |
| `C_resid_sep` | 9,785,380 | 1.9094 | 15.072 | 0.9420 |
| `C_early` | 4,337,376 | 0.7914 | 10.687 | 0.6679 |
| `C_late_shared` | 5,323,400 | 1.5408 | 14.735 | 0.9209 |
| `A_param_matched_b2` | 8,062,726 | 1.3158 | 21.322 | 1.3327 |

- **Seed-0 Screening (`screening_summary.json`)** — selected **`resid`**:

| Candidate | Val Video AUC | `FPR(u=0)` (`τ=0.5`) | `FPR(u=1)` (`τ=0.5`) | Gap | 3-Class Acc |
|---|---:|---:|---:|---:|---:|
| `Model_C_late_seed0` | 0.9898 | 0.0222 | 0.0333 | +0.0111 | 0.9250 |
| `Model_C_resid_seed0` | 0.9914 | 0.0222 | 0.0444 | +0.0222 | 0.9278 |

- **Training runs completed**: `13` runs logged in `training_summary.json`.

## 5. Main Held-Out Test Results (`test_metrics.json`)
Evaluated on `test` (`2160` crops / `45` pairs; thresholds fixed on `val` via `youden`, aggregation `top4_mean`).

| Model (3 seeds) | Fixed `τ` (val) | Seed Video AUC (`mean ± sd`) | Ensemble AUC `[95% CI]` | AP `[95% CI]` | EER | Acc `[95% CI]` | FPR@TPR95 | TPR@FPR1% |
|---|---:|---:|---|---|---:|---|---:|---:|
| `Model_A` | 0.4412 | 0.9807 ± 0.0032 | **0.9827** `[0.9665, 0.9949]` | 0.9852 `[0.9737, 0.995]` | 0.0500 | 0.9472 `[0.9194, 0.9722]` | 0.0500 | 0.7500 |
| `Model_A_b2` | 0.2600 | 0.9906 ± 0.0015 | **0.9938** `[0.9877, 0.9988]` | 0.9942 `[0.9886, 0.9988]` | 0.0333 | 0.9583 `[0.9306, 0.9833]` | 0.0222 | 0.9056 |
| `Model_B` | 0.5542 | 0.9662 ± 0.0064 | **0.9703** `[0.9528, 0.9857]` | 0.9674 `[0.9418, 0.9864]` | 0.1000 | 0.9028 `[0.8667, 0.9361]` | 0.1611 | 0.6278 |
| `Model_C_resid` | 0.5582 | 0.9820 ± 0.0007 | **0.9848** `[0.9717, 0.9958]` | 0.9835 `[0.9667, 0.9961]` | 0.0556 | 0.9306 `[0.9, 0.9583]` | 0.0667 | 0.7333 |

### Paired Bootstrap AUC Differences (`2000×` pair resamples on Test)

| Comparison | AUC Diff | 95% CI | Includes 0? |
|---|---:|---|---|
| `Model_C_resid - Model_A` | +0.0021 | `[-0.0063, 0.0133]` | `True` |
| `Model_C_resid - Model_A_b2` | -0.0090 | `[-0.0184, -0.0014]` | `False` |
| `Model_C_resid - Model_B` | +0.0145 | `[0.0042, 0.0256]` | `False` |

## 6. Enhancement-Gap & Auxiliary 3-Class Table (Val & Test)

| Split | Model | `FPR(REAL, u=0)` | `FPR(REAL, u=1)` | `Gap (u1−u0)` `[95% CI]` | `Recall(FAKE, u=0)` | `Recall(FAKE, u=1)` | Aux 3-Class Acc |
|---|---|---:|---:|---|---:|---:|---:|
| `val` | `Model_A` | 0.0222 | 0.0222 | +0.0000 `[-0.0444, 0.0444]` | 0.9444 | 0.8889 | 0.9083 |
| `val` | `Model_A_b2` | 0.0111 | 0.0667 | +0.0556 `[0.0111, 0.1]` | 0.9444 | 0.9333 | 0.8778 |
| `val` | `Model_B` | 0.0333 | 0.0444 | +0.0111 `[-0.0222, 0.0556]` | 0.9444 | 0.9111 | 0.8444 |
| `val` | `Model_C_resid` | 0.0222 | 0.0222 | +0.0000 `[-0.0333, 0.0333]` | 0.9556 | 0.9222 | 0.9333 |
| `test` | `Model_A` | 0.0111 | 0.0444 | +0.0333 `[0.0, 0.0778]` | 0.9444 | 0.9000 | 0.9111 |
| `test` | `Model_A_b2` | 0.0444 | 0.0778 | +0.0333 `[0.0, 0.0778]` | 0.9778 | 0.9778 | 0.9500 |
| `test` | `Model_B` | 0.0778 | 0.0667 | -0.0111 `[-0.0444, 0.0222]` | 0.9111 | 0.8444 | 0.7944 |
| `test` | `Model_C_resid` | 0.0222 | 0.0556 | +0.0333 `[0.0, 0.0778]` | 0.9333 | 0.8667 | 0.9167 |

## 7. Severity Breakdown (`test_metrics.json`)
*(Speed Mode evaluated `mild` only on `val` and `test`; full `none/mild/medium/strong` severity sweep was skipped per Speed Mode.)*

| Model | Severity | AUC | AP | EER | Acc | FPR@TPR95 | TPR@FPR1% |
|---|---|---:|---:|---:|---:|---:|---:|
| `Model_A` | `mild` | 0.9827 | 0.9852 | 0.0500 | 0.9472 | 0.0500 | 0.7500 |
| `Model_A_b2` | `mild` | 0.9938 | 0.9942 | 0.0333 | 0.9583 | 0.0222 | 0.9056 |
| `Model_B` | `mild` | 0.9703 | 0.9674 | 0.1000 | 0.9028 | 0.1611 | 0.6278 |
| `Model_C_resid` | `mild` | 0.9848 | 0.9835 | 0.0556 | 0.9306 | 0.0667 | 0.7333 |

## 8. Stream-Reliance Test (`Model_C_resid`)

| Split | Condition | Per-Seed AUC (`mean ± sd`) | Ensemble AUC | AUC Drop vs `normal` | `FPR(u=0)` | `FPR(u=1)` | Gap |
|---|---|---:|---:|---:|---:|---:|---:|
| `val` | `normal` | 0.9922 ± 0.0002 | 0.9931 | +0.0000 | 0.0222 | 0.0222 | +0.0000 |
| `val` | `shuffle_e` | 0.9043 ± 0.0269 | 0.9520 | +0.0411 | 0.0000 | 0.0000 | +0.0000 |
| `val` | `shuffle_d` | 0.8903 ± 0.0225 | 0.9239 | +0.0692 | 0.0222 | 0.0111 | -0.0111 |
| `val` | `d_d` | 0.9803 ± 0.0001 | 0.9827 | +0.0104 | 0.0222 | 0.0222 | +0.0000 |
| `test` | `normal` | 0.9820 ± 0.0007 | 0.9848 | +0.0000 | 0.0222 | 0.0556 | +0.0333 |
| `test` | `shuffle_e` | 0.9136 ± 0.0180 | 0.9570 | +0.0278 | 0.0000 | 0.0000 | +0.0000 |
| `test` | `shuffle_d` | 0.8550 ± 0.0311 | 0.8939 | +0.0909 | 0.0333 | 0.0333 | +0.0000 |
| `test` | `d_d` | 0.9824 ± 0.0029 | 0.9844 | +0.0003 | 0.0111 | 0.0333 | +0.0222 |

- `warning_e_unused` (test): `False` (shuffling `e` drops test ensemble AUC by `0.0278`, while shuffling `d` drops it by `0.0909`).

## 9. Ablations, Cross-Dataset & Cross-Enhancer Status
- **Ablations (`C-early`, no-aux, no-stream-dropout, shared-encoder)**: skipped per Speed Mode.
- **Celeb-DF v2**: `skipped` — List_of_testing_videos.txt not found. To run cross-dataset eval, place Celeb-DF v2 under data/raw/Celeb-DF-v2/ containing Celeb-real/, Celeb-synthesis/, YouTube-real/, and List_of_testing_videos.txt.
- **Other FF++ manipulations**: `{'Face2Face': {'present': False, 'num_videos': 0}, 'FaceSwap': {'present': False, 'num_videos': 0}, 'NeuralTextures': {'present': False, 'num_videos': 0}}`
- **Cross-enhancer**: `skipped` — Skipped per Speed Mode configuration (CodeFormer not installed).

## 10. Grad-CAM Explainability (`gradcam_stats.json`)
- **Trained vs Random Sanity Check (Spearman $\rho$)**: `A(d)=0.0169`, `C(d)=0.0987`, `C(e)=-0.0042`.

| Category | Total in Test | Rendered | Mean Central Mass `A(d)` | `C(d)` | `C(e)` | `C(fused)` | Figure |
|---|---:|---:|---:|---:|---:|---:|---|
| `TP` | 908 | 10 | 0.5164 | 0.4708 | 0.5388 | 0.5148 | `runs/v2/figs/gradcam_TP.png` |
| `TN` | 1042 | 10 | 0.1157 | 0.1413 | 0.1841 | 0.154 | `runs/v2/figs/gradcam_TN.png` |
| `FP` | 38 | 10 | 0.2584 | 0.3258 | 0.4597 | 0.4139 | `runs/v2/figs/gradcam_FP.png` |
| `FN` | 172 | 10 | 0.2311 | 0.283 | 0.2399 | 0.2704 | `runs/v2/figs/gradcam_FN.png` |
| `FP_u1_real` | 23 | 10 | 0.3045 | 0.3719 | 0.3928 | 0.4055 | `runs/v2/figs/gradcam_FP_u1_real.png` |

## 11. Limitations
1. **Single manipulation type**: Models were trained and tested exclusively on FF++ c23 `Deepfakes`. Within-dataset AUC (`0.9827–0.9938`) does **not** imply universal deepfake detection on unseen generators (Face2Face, FaceSwap, NeuralTextures, diffusion/reenactment models) or cross-dataset benchmarks (Celeb-DF v2).
2. **Small held-out evaluation size & overlapping CIs**: The test split has only `45` identity pairs (`180` unique videos / `360` video-condition instances). Paired bootstrap CIs for `C_resid - A` include `0`, and parameter-matched `Model_A_b2` outperformed `C_resid` on test AUC.
3. **Speed Mode & single enhancer family**: Val/test evaluated `mild` degradation only (`6` crops/video), and because `realesrgan` is not installed in `.venv`, both `U(x)` and `E(d)` used `GFPGANv1.4` with default full-strength restoration (weight is ignored by v1.4); generalization to unseen upstream enhancers (e.g., Real-ESRGAN, CodeFormer) remains unverified.
4. **Residual enhancement bias**: Although balanced `u` training reduced the calibrated enhancement gap from v1's `+0.10–+0.20` down to `+0.0333` on test, `u=1` genuine faces are still flagged more often than `u=0` genuine faces at the fixed Youden threshold (`0.0556` vs `0.0222` for `C_resid`).
