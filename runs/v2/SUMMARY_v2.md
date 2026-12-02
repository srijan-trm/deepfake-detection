# v2 Pipeline Executive & Technical Summary (`SUMMARY_v2.md`)

A complete, self-contained summary of the **Speed Mode v2** pipeline (`v2-pipeline` branch, FaceForensics++ c23 `Original` + `Deepfakes`), synthesized strictly from logged artifacts in `runs/v2/`, `data/v2/`, `notes/`, `src/`, `app_v2/`, and `demo/`.

---

## 1. Run Overview & Scope

- **Dataset & Subset**: FaceForensics++ (`ff_c23`, `Original` + `Deepfakes`), **300 valid identity pairs** (`1,200` total videos: `600` `REAL` + `600` `FAKE` across `300` `(a, b)` pairs).
- **Identity-Disjoint Splitting (`src/splits.py`)**: Union-find over connected `(a, b)` swap pairs (`seed=2026`), split `70% / 15% / 15%` into **210 train pairs (840 videos)**, **45 val pairs (180 videos)**, and **45 test pairs (180 videos)**; `0` dropped pairs and `0` corrupt videos.
- **Validation-Locked Evaluation**:
  - Crop-to-video aggregation selected on `val`: **`top4_mean`**
  - Operating threshold rule selected on `val`: **`youden`**
  - Confidence intervals: **`2000×` paired cluster bootstrap over `pair_id`**
  - External test lock (`runs/v2/test_eval.lock`): `2026-12-02T16:59:08.821137+00:00`, `config_hash=a8bb4e6f11a6106e10392210d8d6e78e5d4612cc2b524faed315b95dfd218e09`, `forced=False`.
- **Important Scope Note**: Trained and evaluated strictly on **FF++ c23 `Deepfakes`** (`6` crops/video, `mild` severity on `val`/`test`). Cross-dataset (`Celeb-DF v2`), unseen manipulation (`Face2Face`, `FaceSwap`, `NeuralTextures`), and unseen enhancer (`Real-ESRGAN`, `CodeFormer`) benchmarks were skipped in Speed Mode.

---

## 2. Core Findings (Direct Evidence)

### 2.1 Is `Model_C_resid` Better Than `Model_A`?
- **No — not beyond noise vs `Model_A` (`b0`), and outperformed by parameter-matched `Model_A_b2`:**
  - `Model_C_resid` (`9.79M` params) vs `Model_A` (`efficientnet_b0`, `4.34M` params): Ensemble test AUC **`0.9848`** vs **`0.9827`** (`diff = +0.0021`, `95% CI = [-0.0063, 0.0133]`, **includes 0**). On thresholded metrics, `Model_A` slightly edges out `Model_C_resid` (Acc `0.9472 vs 0.9306`, AP `0.9852 vs 0.9835`, EER `0.0500 vs 0.0556`, TPR@FPR1% `0.7500 vs 0.7333`).
  - `Model_C_resid` (`9.79M` params) vs `Model_A_b2` (`efficientnet_b2`, `8.06M` params): `Model_A_b2` achieved **`0.9938`** test AUC, significantly outperforming `Model_C_resid` (`diff = -0.0090`, `95% CI = [-0.0184, -0.0014]`, **excludes 0**).
- **What `Model_C_resid` contributes:**
  - Significantly beats `Model_B` (`e`-only, `0.9703`, `diff = +0.0145`, `95% CI = [0.0042, 0.0256]`).
  - Lower seed-to-seed AUC std (`0.9820 ± 0.0007` vs `0.9807 ± 0.0032` for `Model_A`), 3-class auxiliary head (`0.9167` test acc), and dual-stream (`d`, `e`, `fused`) Grad-CAM maps.

### 2.2 GFPGANv1.4 Behaviour (`weight` Ignored) & Seeding
- **`weight` parameter finding**: Inspecting the installed `GFPGANv1Clean.forward` (`gfpgan/archs/gfpganv1_clean_arch.py`) reveals `forward(self, x, return_latents=False, return_rgb=True, randomize_noise=True, **kwargs)` ignores `weight` via unused `**kwargs`. Consequently, all restoration calls with `GFPGANv1.4` (`E(d)` and `U(x)`) perform **default full-strength restoration (weight is ignored by v1.4)**.
- **Weight sweep confirmation (`runs/v2/tmp_weight_sweep/weight_sweep_summary.json`)**: On 300 fixed train `medium` crops (`150 REAL`, `150 FAKE`, `u=0`), recomputing `e` at weights `0.3`, `0.5`, `0.7`, and `1.0` produced identical `PSNR(d, e)`/`SSIM(d, e)` AUCs (`~0.4215` / `~0.4121`, `max |ΔPSNR| = 0.0185 dB` solely from StyleGAN `randomize_noise=True`).
- **PyTorch RNG determinism**: `src/pairs.py:enhance_rgb` seeds NumPy per sample (`SHA-256`) for degradation `D`, but does **not** seed PyTorch before GFPGAN (`randomize_noise=True`). To ensure identical repeat uploads in the web demo, `app_v2/pipeline.py` deterministically seeds `torch` (`manual_seed` + `cuda.manual_seed_all`) per `(video_sha256, crop_idx)` right before each GFPGAN call.

### 2.3 Pair Similarity Signal Remains Weak Across Severities
- Naive pixel/structural similarity `PSNR(d, e)` and `SSIM(d, e)` cannot reliably separate `REAL` vs `FAKE` across any severity (`train`, `u=0`):
  - `none` (`n=705`): PSNR AUC `0.4825` (`sep=0.5175`), SSIM AUC `0.4318` (`sep=0.5682`)
  - `mild` (`n=1402`): PSNR AUC `0.4755` (`sep=0.5245`), SSIM AUC `0.4437` (`sep=0.5563`)
  - `medium` (`n=1072`): PSNR AUC `0.4644` (`sep=0.5356`), SSIM AUC `0.4375` (`sep=0.5625`)
  - `strong` (`n=341`): PSNR AUC `0.5455` (`sep=0.5455`), SSIM AUC `0.5449` (`sep=0.5449`)
- Meanwhile, upstream beautification `u=1` vs `u=0` on `REAL` crops shifts reconstruction similarity noticeably (`train_mild_REAL_u1_vs_u0` PSNR AUC `0.6812`, SSIM AUC `0.6703`), underscoring why balanced `u` across both `REAL` and `FAKE` is critical.

### 2.4 Balanced `u` Training, Stream Reliance & Grad-CAM
- **Residual enhancement gap**: Balanced `u ~ Bernoulli(0.3)` + `GroupBalancedSampler` keeps the held-out test enhancement gap (`FPR(REAL, u=1) − FPR(REAL, u=0)`) at **`+0.0333`** (`[0.0, 0.0778]`) across `Model_A`, `Model_A_b2`, and `Model_C_resid`.
- **Stream reliance (`Model_C_resid` test)**: `warning_e_unused = False`; shuffling `e` drops test ensemble AUC by `0.0278` (`0.9848 -> 0.9570`), while shuffling `d` drops it by `0.0909` (`0.9848 -> 0.8939`).
- **Grad-CAM sanity & central mass (`runs/v2/gradcam_stats.json`)**: Trained-vs-random Spearman correlation confirms low memorization (`A(d)=0.0169`, `C(d)=0.0987`, `C(e)=-0.0042`). Mean central mass on test crops is much higher on true positives (`TP`: `C(fused)=0.5148`) than true negatives (`TN`: `C(fused)=0.1540`).

---

## 3. Held-Out Test Performance (`runs/v2/final/test_metrics.json`)

Evaluated on `test` (`45` pairs / `180` unique videos / `360` `(video_id, u)` instances / `2,160` crops, `mild` severity, `top4_mean`, val-locked `youden` threshold):

| Model (3 seeds) | Params | GFLOPs | Val `τ` | Seed AUC (`mean ± sd`) | Ensemble AUC `[95% CI]` | Acc `[95% CI]` | EER | FPR@TPR95 | TPR@FPR1% | Test Gap (`u1−u0`) |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| `Model_A` | `4.34M` | `0.7697` | `0.4412` | `0.9807 ± 0.0032` | **`0.9827`** `[0.9665, 0.9949]` | `0.9472` `[0.9194, 0.9722]` | `0.0500` | `0.0500` | `0.7500` | `+0.0333` |
| `Model_A_b2` | `8.06M` | `1.3158` | `0.2600` | `0.9906 ± 0.0015` | **`0.9938`** `[0.9877, 0.9988]` | `0.9583` `[0.9306, 0.9833]` | `0.0333` | `0.0222` | `0.9056` | `+0.0333` |
| `Model_B` | `4.34M` | `0.7697` | `0.5542` | `0.9662 ± 0.0064` | **`0.9703`** `[0.9528, 0.9857]` | `0.9028` `[0.8667, 0.9361]` | `0.1000` | `0.1611` | `0.6278` | `-0.0111` |
| `Model_C_resid` | `9.79M` | `1.9094` | `0.5582` | `0.9820 ± 0.0007` | **`0.9848`** `[0.9717, 0.9958]` | `0.9306` `[0.9000, 0.9583]` | `0.0556` | `0.0667` | `0.7333` | `+0.0333` |

---

## 4. Cache Integrity & Demo Setup

- **Cache Build (`data/v2/cache/cache_manifest.csv`)**: `9,356` valid rows (`0` GFPGAN enhancement failures across `9,356` attempts; `4` RetinaFace detection misses on train `Deepfakes_569_921`; `0.0 pp` failure-rate gap between real and fake).
- **Web App (`app_v2/main.py`, `app_v2/pipeline.py`, `app_v2/templates/index.html`)**:
  - Serves `Model_C_resid` (default), `Model_A_b2`, and `Model_A` on `http://127.0.0.1:5001`.
  - Uses `src/pairs.py` (`8` crops, `severity="none"`, `u=0`), deterministic per-crop PyTorch seeding, template auto-reload (`TEMPLATES_AUTO_RELOAD=True`), and presentation-ready UI.
- **Presentation Clips & Batch Verifier (`demo/`)**:
  - `demo/clips/` holds 8 test-split clips (`4 REAL`, `4 FAKE`, including clear FP `original_445.mp4` and FN `Deepfakes_118_120.mp4`).
  - `demo/run_demo.py` scores all 8 clips cleanly (`8/8 OK`, `2.56–6.08s/clip`) and writes results to `demo/outputs/summary.csv` and `demo/outputs/<clip>/`.

---

## 5. Key Limitations & Artifact Index

1. **Single manipulation family (`Deepfakes` only)** and **no cross-dataset evaluation** (`Celeb-DF v2` skipped).
2. **Small test size (`45` pairs)** with overlapping CIs (`C_resid - A` includes `0`; `A_b2` outperforms `C_resid`).
3. **Speed Mode scope & single enhancer**: Val/test evaluated `mild` only (`6` crops/video); `realesrgan` missing, so both `U(x)` and `E(d)` ran `GFPGANv1.4` with default full-strength restoration (`weight` is ignored by v1.4).
4. **Remaining `u=1` gap (`+0.0333`)**: Still slightly more FPs on enhanced genuine faces than raw genuine faces.

### Key File Index
- **Methodology & Audit**: [notes/METHOD.md](file:///home/mstr/projects/deepfake_video/notes/METHOD.md), [notes/AUDIT.md](file:///home/mstr/projects/deepfake_video/notes/AUDIT.md)
- **Programmatic Results & Diagnostics**: [runs/v2/RESULTS_v2.md](file:///home/mstr/projects/deepfake_video/runs/v2/RESULTS_v2.md), [runs/v2/final/test_metrics.json](file:///home/mstr/projects/deepfake_video/runs/v2/final/test_metrics.json), [runs/v2/severity_signal.json](file:///home/mstr/projects/deepfake_video/runs/v2/severity_signal.json), [runs/v2/tmp_weight_sweep/weight_sweep_summary.json](file:///home/mstr/projects/deepfake_video/runs/v2/tmp_weight_sweep/weight_sweep_summary.json)
- **Core Modules**: [src/pairs.py](file:///home/mstr/projects/deepfake_video/src/pairs.py), [src/splits.py](file:///home/mstr/projects/deepfake_video/src/splits.py), [src/data.py](file:///home/mstr/projects/deepfake_video/src/data.py), [src/models.py](file:///home/mstr/projects/deepfake_video/src/models.py), [src/eval_metrics.py](file:///home/mstr/projects/deepfake_video/src/eval_metrics.py)
- **Demo App & Verification**: [app_v2/main.py](file:///home/mstr/projects/deepfake_video/app_v2/main.py), [app_v2/pipeline.py](file:///home/mstr/projects/deepfake_video/app_v2/pipeline.py), [app_v2/templates/index.html](file:///home/mstr/projects/deepfake_video/app_v2/templates/index.html), [demo/run_demo.py](file:///home/mstr/projects/deepfake_video/demo/run_demo.py)
