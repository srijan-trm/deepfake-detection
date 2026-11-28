"""Compare enhancement variants (a)-(e) on 12 fixed REAL crops with ArcFace cosine similarity.

Variants:
  (a) current: deg(7x7, s=1.5, 0.5x, q=30) -> GFPGANv1.4 (has_aligned=True)
  (b) no_deg : c23 crop directly           -> GFPGANv1.4 (has_aligned=True)
  (c) mild_deg: deg(3x3, s=0.75, 0.75x, q=65) -> GFPGANv1.4 (has_aligned=True)
  (d) auto_align: deg(7x7, s=1.5, 0.5x, q=30) -> GFPGANv1.4 (has_aligned=False, paste_back=True, weight=0.5)
  (e) low_weight: deg(3x3, s=0.75, 0.75x, q=65) -> GFPGANv1.4 (has_aligned=False, paste_back=True, weight=0.3)

Note: (a) already uses has_aligned=True, so (d) tests has_aligned=False (5-landmark
alignment + paste_back). Only GFPGANv1.4 is present in weights/.
Saves results/enhancement_variants_comparison.png and results/enhancement_variants_metrics.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from facexlib.recognition import init_recognition_model
from gfpgan import GFPGANer
from PIL import Image, ImageDraw

from src.image_pipeline.config import GFPGAN_MODEL_PATH, PROJECT_ROOT
from src.image_pipeline.degrade import degrade


FIXED_CROP_IDS = [
    "060_f0", "946_f0", "100_f0", "646_f0", "566_f0", "558_f0",
    "263_f0", "284_f0", "699_f0", "734_f0", "053_f0", "095_f0",
]


def run_gfpgan(
    restorer: GFPGANer,
    img: np.ndarray,
    has_aligned: bool,
    weight: float = 0.5,
) -> np.ndarray:
    h, w = img.shape[:2]
    if has_aligned:
        img_512 = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LANCZOS4)
        _, restored_faces, _ = restorer.enhance(
            img_512, has_aligned=True, paste_back=True, weight=weight
        )
        out = restored_faces[0]
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_LANCZOS4)
    else:
        _, _, restored_img = restorer.enhance(
            img, has_aligned=False, paste_back=True, weight=weight
        )
        if restored_img is None:
            return img.copy()
        return cv2.resize(restored_img, (w, h), interpolation=cv2.INTER_LANCZOS4)


@torch.no_grad()
def arcface_embedding(rec_model: torch.nn.Module, img_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).sub(0.5).div(0.5).unsqueeze(0).to(device)
    emb = rec_model(t)
    return F.normalize(emb, dim=1)


def main() -> None:
    os.chdir(PROJECT_ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    idx_df = pd.read_csv("data/faces/index.csv")
    idx_df["crop_id"] = idx_df["crop_path"].apply(lambda p: Path(p).stem)
    real_df = idx_df[idx_df["label"] == "REAL"].set_index("crop_id")
    sub_df = real_df.loc[FIXED_CROP_IDS].reset_index()

    restorer = GFPGANer(
        model_path=str(GFPGAN_MODEL_PATH),
        upscale=1,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
        device=device,
    )
    rec_model = init_recognition_model("arcface", device=device)
    rec_model.eval()

    variants = [
        ("a_current", "a) current (aligned=T, deg)"),
        ("b_no_deg", "b) no deg (aligned=T, c23)"),
        ("c_mild_deg", "c) mild deg (aligned=T)"),
        ("d_auto_align", "d) aligned=F, w=0.5 (deg)"),
        ("e_mild_w03", "e) aligned=F, w=0.3 (mild)"),
    ]

    sims: dict[str, list[float]] = {k: [] for k, _ in variants}
    grid_rows: list[dict] = []

    for r in sub_df.itertuples(index=False):
        src_bgr = cv2.imread(str(r.crop_path), cv2.IMREAD_COLOR)
        src_emb = arcface_embedding(rec_model, src_bgr, device)

        deg_full = degrade(src_bgr)
        deg_mild = degrade(src_bgr, blur_ksize=(3, 3), blur_sigma=0.75, scale_factor=0.75, jpeg_quality=65)

        outs = {
            "a_current": run_gfpgan(restorer, deg_full, has_aligned=True),
            "b_no_deg": run_gfpgan(restorer, src_bgr, has_aligned=True),
            "c_mild_deg": run_gfpgan(restorer, deg_mild, has_aligned=True),
            "d_auto_align": run_gfpgan(restorer, deg_full, has_aligned=False, weight=0.5),
            "e_mild_w03": run_gfpgan(restorer, deg_mild, has_aligned=False, weight=0.3),
        }

        row_entry = {"crop_id": r.crop_id, "src": src_bgr, "variants": {}}
        for k, img_out in outs.items():
            emb = arcface_embedding(rec_model, img_out, device)
            cos = float((src_emb * emb).sum().item())
            sims[k].append(cos)
            row_entry["variants"][k] = (img_out, cos)
        grid_rows.append(row_entry)

    # Render comparison sheet (12 rows x 6 cols: Source + a..e)
    tile, pad, header_h, lbl_h = 192, 8, 30, 18
    cols = 1 + len(variants)
    w = cols * tile + (cols + 1) * pad
    h = header_h + len(grid_rows) * (tile + lbl_h + pad) + pad
    canvas = Image.new("RGB", (w, h), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)

    col_headers = ["REAL (c23 source)"] + [label for _, label in variants]
    for c, ch in enumerate(col_headers):
        draw.text((pad + c * (tile + pad), 8), ch, fill=(210, 225, 245))

    for r_i, item in enumerate(grid_rows):
        y0 = header_h + pad + r_i * (tile + lbl_h + pad)
        src_rgb = Image.fromarray(cv2.cvtColor(cv2.resize(item["src"], (tile, tile)), cv2.COLOR_BGR2RGB))
        canvas.paste(src_rgb, (pad, y0))
        draw.text((pad, y0 + tile + 2), f"{item['crop_id']} (ref=1.000)", fill=(130, 230, 140))

        for c_i, (vk, _) in enumerate(variants, start=1):
            x0 = pad + c_i * (tile + pad)
            out_bgr, cos = item["variants"][vk]
            out_rgb = Image.fromarray(cv2.cvtColor(cv2.resize(out_bgr, (tile, tile)), cv2.COLOR_BGR2RGB))
            canvas.paste(out_rgb, (x0, y0))
            draw.text((x0, y0 + tile + 2), f"cos={cos:.3f}", fill=(235, 235, 235))

    out_png = Path("results/enhancement_variants_comparison.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)

    summary = {}
    print("=== ArcFace Cosine Similarity vs. REAL c23 source (12 crops) ===")
    for k, label in variants:
        arr = np.asarray(sims[k], dtype=np.float64)
        summary[k] = {
            "label": label,
            "mean_cos": round(float(arr.mean()), 4),
            "sd_cos": round(float(arr.std(ddof=1)), 4),
            "min_cos": round(float(arr.min()), 4),
            "max_cos": round(float(arr.max()), 4),
            "per_crop": {cid: round(s, 4) for cid, s in zip(FIXED_CROP_IDS, sims[k])},
        }
        print(f"{label:<32} mean={arr.mean():.4f} ± {arr.std(ddof=1):.4f} (min={arr.min():.4f}, max={arr.max():.4f})")

    out_json = Path("results/enhancement_variants_metrics.json")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_png} and {out_json}")


if __name__ == "__main__":
    main()
