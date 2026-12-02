# v2 Methodology (`notes/METHOD.md`)

This document describes the canonical data generation, enhancement, splitting, and evaluation methodology implemented in the v2 pipeline (`src/pairs.py`, `src/splits.py`, `src/data.py`, `src/models.py`, `scripts/`).

---

## 1. Canonical Sample Pipeline (`src/pairs.py`)

For every video frame crop, samples are generated in the exact fixed order:

```text
x  = 224x224 uint8 RGB square face crop (margin 1.3 around largest RetinaFace bbox, INTER_AREA)
x' = U(x) if u == 1 else x            (upstream beautification)
d  = D(x', severity, rng)             (degradation)
e  = E(d)                             (post-degradation forensic enhancement)
r  = clamp((e - d) * 5.0, -1, 1)      (scaled residual after paired augmentations)
```

Models **only ever see `d` and `e` (and `r`)**. Neither `x` nor `x'` is ever passed to any classifier.

### Deterministic Per-Sample Seeding
Every sample uses a deterministic 64-bit NumPy seed derived from `SHA-256(f"{video_id}|{crop_idx}|{variant}")` (`make_sample_seed`) for degradation `D` and cache assignment. Cached `d` and `e` images are stored as lossless RGB PNGs with identical size (`224×224`), colour space (`RGB`), and PNG compression settings so file format or encoder metadata is never a label cue. Note that `src/pairs.py:enhance_rgb` does **not** seed PyTorch before calling GFPGAN (`GFPGANv1Clean` runs with `randomize_noise=True`, introducing ~0.01–0.02 dB jitter per call); for reproducible live serving, `app_v2/pipeline.py` seeds `torch` deterministically from `(video_sha256, crop_idx)` before each GFPGAN call.

---

## 2. Degradation `D(x', severity, rng)`

Applied in uint8 RGB in the fixed order: **Gaussian blur → downscale → upscale back to `224×224` → Gaussian noise → JPEG re-compression** (converting explicitly `RGB → BGR → JPEG → BGR → RGB`):

| Severity | Blur $\sigma$ | Downscale Factor | Down / Up Interp | Noise $\sigma$ (uint8) | JPEG Quality |
|---|---|---|---|---|---|
| `none` | identity | identity | — | 0 | — |
| `mild` *(legacy Variant `e`)* | `0.75` (`3×3`) | `1/0.75` (`0.75×`, `168×168`) | `INTER_LINEAR` / `INTER_LINEAR` | `0` | `65` |
| `medium` | `U[1.0, 2.0]` | `U[2.0, 3.0]` | random / `INTER_CUBIC` | `U[2.0, 6.0]` | `U[50, 75]` |
| `strong` | `U[1.5, 3.0]` | `U[3.0, 4.0]` | random / `INTER_CUBIC` | `U[4.0, 10.0]` | `U[30, 55]` |

*Note*: Per the v2 spec, `severity="mild"` reuses the exact legacy `"variant e"` parameters from v1 (`degrade_and_enhance.py`), while `medium` and `strong` sample parameters from the table and log them per sample as `degrade_params_json`.

---

## 3. Enhancement `E(d)` & Failure Guard

- **Model**: `GFPGANv1.4` (`arch="clean"`, `channel_multiplier=2`, `upscale=1`, `bg_upsampler=None`), `has_aligned=False`, `paste_back=True`, **default full-strength restoration (weight is ignored by v1.4)** (`GFPGANv1Clean.forward` swallows `weight` in `**kwargs`), run under `fp16` autocast (`batch_size=1`).
- **512-Resize Geometry Trick**: Before calling GFPGAN, `d` (`224×224`) is upscaled to `512×512` (`INTER_CUBIC`) so GFPGAN's internal detector reliably locates facial landmarks; the restored image is resized back to `224×224` with `INTER_AREA`.
- **No Silent Substitution**: If GFPGAN detects no face or raises an error (`enh_ok=False`), the sample is **dropped** from `cache_manifest.csv` (never replaced by `d`).
- **Label-Leakage Guard**: Real vs. fake enhancement failure rates are audited per split and severity; any discrepancy `> 2.0` percentage points halts cache generation (`0.0 pp` observed in v2).

---

## 4. Upstream Beautification `U(x)` & Why Enhancement Is Balanced Across Labels

`u ∈ {0, 1}` simulates whether an uploaded face was already beautified upstream before entering the forensic pipeline:
- **Upstream Enhancer**: `U(x)` runs `GFPGANv1.4` using **default full-strength restoration (weight is ignored by v1.4)** (a nominal `w ~ U[0.3, 1.0]` was sampled for logging only) through the same `512×512` geometry-preserving pipeline. *(Note: `realesrgan` is not installed in `.venv`, so `GFPGANv1.4` was used consistently rather than silently substituting another enhancer.)*
- **Why `u` Must Be Balanced Across Both REAL and FAKE**:
  In v1, `REAL` used `(deg, enh)` while `ENHANCED-REAL` duplicated the same crops as `(enh, enh2)`, and `FAKE` mixed 50/50 `(deg, enh)` and `(enh, enh2)`. That conflated enhancement pass count with class identity.
  In v2, `u ~ Bernoulli(0.3)` is applied **independently and equally to both REAL and FAKE** in training, and `val`/`test` evaluate both `u=0` and `u=1` on **both** REAL and FAKE (`90 REAL u=0`, `90 ENHANCED-REAL u=1`, `90 FAKE u=0`, `90 FAKE u=1`). Furthermore, `GroupBalancedSampler` balances all 4 `(REAL/FAKE × u)` groups evenly in every training batch. Consequently, enhancement status cannot serve as a shortcut for the fake/real decision, while the 3-class auxiliary head (`REAL / ENHANCED-REAL / FAKE`, weight `0.3`) remains strictly secondary to the primary binary objective.

---

## 5. Leakage-Free Splits, Pair-Level Bootstrap & Locked Test

- **Connected-Component Splitting (`src/splits.py`)**: Every FF++ c23 `Deepfakes/<a>_<b>.mp4` links original identities `a` and `b`. Union-find groups all linked identities into disjoint components (500 pairs; 300 pairs in Speed Mode), assigned `70% / 15% / 15%` (`210 / 45 / 45` pairs, `seed=2026`). Any component with a corrupt or insufficient-frame video is dropped as a whole.
- **Validation-Only Selection (`scripts/evaluate.py`)**: Crop-to-video aggregation (`mean` vs `top4_mean` over `(video_id, u)`), operating threshold (`eer` vs `youden`), and C fusion architecture (`C-late` vs `C-resid`) are chosen strictly on `val`.
- **Pair-Level Bootstrap & External Test Lock (`scripts/eval_final.py`)**: Because `(a, b, a_b, b_a)` share identity, `2000×` bootstrap CIs resample **`pair_id`s** (not crops or individual videos), using identical bootstrap resamples for paired AUC differences. Test evaluation runs once and writes an external lock (`runs/v2/test_eval.lock`) with timestamp and config SHA-256 hash, refusing re-execution without `--force --force-reason`.
