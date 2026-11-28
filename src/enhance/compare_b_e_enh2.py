"""Compare variants b and e through enh and enh2 on the 12 fixed crops.

Computes for both b (no_deg, aligned=T) and e (mild_deg, aligned=F, w=0.3):
  - Sharpness (variance of Laplacian) of source, enh, and enh2
  - Mean absolute pixel difference (0-255) between source and enh
  - ArcFace identity cosine similarity for enh and enh2 vs. source

Saves contact sheet results/enh2_b_vs_e_sheet.png and prints one summary table.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from facexlib.recognition import init_recognition_model
from gfpgan import GFPGANer
from PIL import Image, ImageDraw

from src.enhance.compare_variants import FIXED_CROP_IDS, arcface_embedding, run_gfpgan
from src.image_pipeline.config import GFPGAN_MODEL_PATH, PROJECT_ROOT
from src.image_pipeline.degrade import degrade


def laplacian_var(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main() -> None:
    os.chdir(PROJECT_ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    idx_df = pd.read_csv("data/faces/index.csv")
    idx_df["crop_id"] = idx_df["crop_path"].apply(lambda p: Path(p).stem)
    sub_df = idx_df[idx_df["label"] == "REAL"].set_index("crop_id").loc[FIXED_CROP_IDS].reset_index()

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

    records: dict[str, dict[str, list[float]]] = {
        v: {"lap_src": [], "lap_enh": [], "lap_enh2": [], "mad_src_enh": [], "cos_enh": [], "cos_enh2": []}
        for v in ("b", "e")
    }
    sheet_rows: list[dict] = []

    for r in sub_df.itertuples(index=False):
        src_bgr = cv2.imread(str(r.crop_path), cv2.IMREAD_COLOR)
        src_emb = arcface_embedding(rec_model, src_bgr, device)
        lap_src = laplacian_var(src_bgr)

        # Variant b: no extra degradation, has_aligned=True
        b_enh = run_gfpgan(restorer, src_bgr, has_aligned=True)
        b_enh2 = run_gfpgan(restorer, b_enh, has_aligned=True)

        # Variant e: mild degradation, has_aligned=False, weight=0.3
        mild_deg = degrade(src_bgr, blur_ksize=(3, 3), blur_sigma=0.75, scale_factor=0.75, jpeg_quality=65)
        e_enh = run_gfpgan(restorer, mild_deg, has_aligned=False, weight=0.3)
        e_enh2 = run_gfpgan(restorer, e_enh, has_aligned=False, weight=0.3)

        row_data = {"crop_id": r.crop_id, "src": src_bgr, "lap_src": lap_src}
        for v_key, enh_img, enh2_img in [("b", b_enh, b_enh2), ("e", e_enh, e_enh2)]:
            lap_e1 = laplacian_var(enh_img)
            lap_e2 = laplacian_var(enh2_img)
            mad = float(np.mean(np.abs(src_bgr.astype(np.float32) - enh_img.astype(np.float32))))
            cos1 = float((src_emb * arcface_embedding(rec_model, enh_img, device)).sum().item())
            cos2 = float((src_emb * arcface_embedding(rec_model, enh2_img, device)).sum().item())

            records[v_key]["lap_src"].append(lap_src)
            records[v_key]["lap_enh"].append(lap_e1)
            records[v_key]["lap_enh2"].append(lap_e2)
            records[v_key]["mad_src_enh"].append(mad)
            records[v_key]["cos_enh"].append(cos1)
            records[v_key]["cos_enh2"].append(cos2)

            row_data[v_key] = {"enh2": enh2_img, "lap_enh2": lap_e2, "cos_enh2": cos2}
        sheet_rows.append(row_data)

    # Render contact sheet: 12 rows x 3 cols (Source | b enh2 | e enh2)
    tile, pad, header_h, lbl_h = 192, 10, 30, 18
    cols = 3
    w = cols * tile + (cols + 1) * pad
    h = header_h + len(sheet_rows) * (tile + lbl_h + pad) + pad
    canvas = Image.new("RGB", (w, h), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)

    headers = ["REAL (c23 source)", "b) enh2 (no deg, aligned=T)", "e) enh2 (mild, aligned=F, w=0.3)"]
    for c, hdr in enumerate(headers):
        draw.text((pad + c * (tile + pad), 8), hdr, fill=(210, 225, 245))

    for r_i, item in enumerate(sheet_rows):
        y0 = header_h + pad + r_i * (tile + lbl_h + pad)
        src_rgb = Image.fromarray(cv2.cvtColor(cv2.resize(item["src"], (tile, tile)), cv2.COLOR_BGR2RGB))
        canvas.paste(src_rgb, (pad, y0))
        draw.text((pad, y0 + tile + 2), f"{item['crop_id']} lap={item['lap_src']:.1f}", fill=(130, 230, 140))

        for c_i, v_key in enumerate(("b", "e"), start=1):
            x0 = pad + c_i * (tile + pad)
            v_info = item[v_key]
            rgb = Image.fromarray(cv2.cvtColor(cv2.resize(v_info["enh2"], (tile, tile)), cv2.COLOR_BGR2RGB))
            canvas.paste(rgb, (x0, y0))
            draw.text(
                (x0, y0 + tile + 2),
                f"cos={v_info['cos_enh2']:.3f} lap={v_info['lap_enh2']:.1f}",
                fill=(235, 235, 235),
            )

    out_png = Path("results/enh2_b_vs_e_sheet.png")
    canvas.save(out_png)

    # Print one summary table
    summary = {}
    print("=== Variants b vs e (12 crops, mean ± sd) ===")
    print(
        f"{'Variant':<8} {'Lap(src)':<16} {'Lap(enh)':<16} {'Lap(enh2)':<16} "
        f"{'MAD(src,enh)':<15} {'Cos(enh)':<16} {'Cos(enh2)':<16}"
    )
    print("-" * 105)
    for v_key in ("b", "e"):
        summary[v_key] = {}
        parts = []
        for metric in ("lap_src", "lap_enh", "lap_enh2", "mad_src_enh", "cos_enh", "cos_enh2"):
            arr = np.asarray(records[v_key][metric], dtype=np.float64)
            m, s = float(arr.mean()), float(arr.std(ddof=1))
            summary[v_key][metric] = {"mean": round(m, 4), "sd": round(s, 4)}
            fmt = f"{m:.1f}±{s:.1f}" if metric.startswith("lap") else (f"{m:.2f}±{s:.2f}" if metric == "mad_src_enh" else f"{m:.4f}±{s:.4f}")
            parts.append(fmt)
        print(f"{v_key:<8} {parts[0]:<16} {parts[1]:<16} {parts[2]:<16} {parts[3]:<15} {parts[4]:<16} {parts[5]:<16}")

    out_json = Path("results/enh2_b_vs_e_metrics.json")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_png} and {out_json}")


if __name__ == "__main__":
    main()
