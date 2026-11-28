# Video Pipeline Specification (Variant e)

## Degradation
- **Input**: `224×224` face crop from `data/faces/<split>/<label>/<video>_f<k>.jpg` (FF++ c23)
- **Function**: `degrade()` in `src/image_pipeline/degrade.py`
- **Settings**:
  - `blur_ksize = (3, 3)`
  - `blur_sigma = 0.75`
  - `scale_factor = 0.75` (downscale to `168×168`, then upscale back to `224×224` with `INTER_LINEAR`)
  - `jpeg_quality = 65`
- **Output**: `data/enhanced/deg/<split>/<source_label>/<crop>.jpg`

## GFPGAN Enhancement
- **Model**: `weights/GFPGANv1.4.pth` (`arch="clean"`, `channel_multiplier=2`, `upscale=1`, `bg_upsampler=None`)
- **Call settings**: `has_aligned=False`, `paste_back=True`, `weight=0.3`
- **Pass 1 (`enh`)**: GFPGAN receives the **mildly degraded `224×224` crop (`deg`)** as input → `data/enhanced/enh/<split>/<source_label>/<crop>.jpg`
- **Pass 2 (`enh2`)**: GFPGAN receives the **first-pass enhanced `224×224` crop (`enh`)** as input → `data/enhanced/enh2/<split>/<source_label>/<crop>.jpg`
- Same degradation and GFPGAN settings apply identically to `REAL`, `ENHANCED-REAL`, and `FAKE`.

## 3-Class Table Rules (`data/enhanced/dataset.csv`)
| Class | Source (`manifest.csv`) | `X` (`x_path`) | `enhance(X)` (`x_enh_path`) |
|---|---|---|---|
| **REAL** | `REAL` | `deg` | `enh` |
| **ENHANCED-REAL** | `REAL` | `enh` | `enh2` |
| **FAKE** | `FAKE` | Equal mix per video: 50% `deg`, 50% `enh` | `enh` (for `deg`), `enh2` (for `enh`) |

Splits (`train` / `val` / `test`) are read exclusively from `manifest.csv`.
