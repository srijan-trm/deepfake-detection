"""Add low_id column (cos_enh2 < 0.85) to data/enhanced/dataset.csv and inspect stats.

Also computes:
  - Flagged (low_id) counts per split, label, and x_version
  - Contact sheet of the 12 lowest-identity enh2 crops beside their source crops
  - Mean identity cosine per class
  - Sharpness (Laplacian variance) per class and version
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def laplacian_var(img_path: Path) -> float:
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Cannot read {img_path}")
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def main() -> None:
    ds_path = Path("data/enhanced/dataset.csv")
    scores_path = Path("data/enhanced/identity_scores.csv")

    df = pd.read_csv(ds_path)
    scores = pd.read_csv(scores_path)
    scores["crop_id"] = scores["crop_path"].apply(lambda p: Path(p).stem)
    scores["source_label"] = scores["label"]

    merged = df.merge(
        scores[["crop_id", "split", "source_label", "crop_path", "cos_enh", "cos_enh2"]],
        on=["crop_id", "split", "source_label"],
        how="left",
        validate="many_to_one",
    )
    assert not merged["cos_enh2"].isna().any(), "Missing identity scores for some dataset rows"

    merged["low_id"] = merged["cos_enh2"] < 0.85
    # Save dataset.csv with low_id column (keep original columns + low_id)
    out_cols = [
        "crop_id", "video", "pair_id", "frame_idx", "split",
        "source_label", "label", "x_version", "x_path", "x_enh_path", "low_id",
    ]
    merged[out_cols].to_csv(ds_path, index=False)

    print("=== Flagged low_id (cos_enh2 < 0.85) counts per split, label, x_version ===")
    flagged = merged[merged["low_id"]]
    print(flagged.groupby(["split", "label", "x_version"]).size().unstack(fill_value=0))
    print(f"Total flagged rows in dataset.csv: {len(flagged)} / {len(merged)}")

    print("\n=== Mean Identity Cosine per Class ===")
    for lbl in ("REAL", "ENHANCED-REAL", "FAKE"):
        sub = merged[merged["label"] == lbl]
        print(
            f"{lbl:<14} cos_enh={sub['cos_enh'].mean():.4f}±{sub['cos_enh'].std(ddof=1):.4f} | "
            f"cos_enh2={sub['cos_enh2'].mean():.4f}±{sub['cos_enh2'].std(ddof=1):.4f}"
        )

    print("\n=== Sharpness (Laplacian variance) per Class and Version ===")
    sharp_stats = {}
    for lbl in ("REAL", "ENHANCED-REAL", "FAKE"):
        sub = merged[merged["label"] == lbl]
        lx = np.array([laplacian_var(Path(p)) for p in sub["x_path"]])
        le = np.array([laplacian_var(Path(p)) for p in sub["x_enh_path"]])
        sharp_stats[lbl] = {
            "x_mean": round(float(lx.mean()), 2),
            "x_sd": round(float(lx.std(ddof=1)), 2),
            "x_enh_mean": round(float(le.mean()), 2),
            "x_enh_sd": round(float(le.std(ddof=1)), 2),
        }
        print(
            f"{lbl:<14} X: {lx.mean():.1f}±{lx.std(ddof=1):.1f} | "
            f"enhance(X): {le.mean():.1f}±{le.std(ddof=1):.1f}"
        )

    # 12 lowest-identity enh2 crops beside their source crops
    low12 = scores.sort_values("cos_enh2", ascending=True).head(12).reset_index(drop=True)
    tile, pad, header_h, lbl_h = 192, 10, 28, 20
    cols, rows = 4, 6  # 6 pairs on left 2 cols, 6 pairs on right 2 cols -> compact 4x6 grid
    # Actually 12 rows x 2 cols is clearer or 6 rows x 4 cols (2 pairs per row)
    w = cols * tile + (cols + 1) * pad
    h = header_h + rows * (tile + lbl_h + pad) + pad
    sheet = Image.new("RGB", (w, h), (22, 22, 26))
    draw = ImageDraw.Draw(sheet)
    for c, title in enumerate(["Source (c23)", "enh2 (lowest cos)", "Source (c23)", "enh2 (lowest cos)"]):
        draw.text((pad + c * (tile + pad), 6), title, fill=(210, 225, 245))

    for i, r in enumerate(low12.itertuples(index=False)):
        row_idx = i // 2
        col_pair = i % 2
        y0 = header_h + pad + row_idx * (tile + lbl_h + pad)
        x_src = pad + (col_pair * 2) * (tile + pad)
        x_enh2 = pad + (col_pair * 2 + 1) * (tile + pad)

        src_p = Path(str(r.crop_path))
        enh2_p = Path("data/enhanced/enh2") / str(r.split) / str(r.source_label) / src_p.name
        sheet.paste(Image.open(src_p).convert("RGB").resize((tile, tile)), (x_src, y0))
        sheet.paste(Image.open(enh2_p).convert("RGB").resize((tile, tile)), (x_enh2, y0))
        draw.text((x_src, y0 + tile + 3), f"{r.crop_id} ({r.source_label}/{r.split})", fill=(140, 230, 150))
        draw.text((x_enh2, y0 + tile + 3), f"cos_enh2={r.cos_enh2:.3f}", fill=(255, 130, 130))

    out_png = Path("results/lowest_identity_enh2_12.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    print(f"\nSaved {out_png}")

    stats_out = {
        "sharpness_laplacian_var": sharp_stats,
        "lowest_12_enh2": low12[["crop_id", "split", "source_label", "cos_enh", "cos_enh2"]].to_dict("records"),
    }
    Path("results/dataset_quality_stats.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
