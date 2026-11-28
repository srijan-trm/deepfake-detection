"""Module 2 – GFPGAN face enhancement.

Reads a metadata CSV, enhances every image found in --src_col with
GFPGANv1.4, saves results under --out_dir, and writes a new metadata
CSV with the added output-path column.

Default mode (no extra args):
    reads  outputs/metadata.csv        (src_col = deg_path)
    writes outputs/enh/{split}/{label}/
    saves  outputs/metadata_enh.csv    (adds enh_path)

Second-pass mode (double enhancement):
    --input  outputs/metadata_enh.csv
    --src_col enh_path
    --out_dir enh2
    --out_col enh2_path
    --out_csv outputs/metadata_enh2.csv
"""

import argparse
import os
import time

import cv2
import pandas as pd
import torch
from gfpgan import GFPGANer

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(
        description="Enhance faces with GFPGAN (supports multiple passes)"
    )
    parser.add_argument(
        "--input",
        default=os.path.join("outputs", "metadata.csv"),
        help="Input metadata CSV (default: outputs/metadata.csv)",
    )
    parser.add_argument(
        "--src_col",
        default="deg_path",
        help="Column name that contains the source image paths (default: deg_path)",
    )
    parser.add_argument(
        "--out_dir",
        default="enh",
        help="Sub-directory under outputs/ for enhanced images (default: enh)",
    )
    parser.add_argument(
        "--out_col",
        default=None,
        help="Column name for the output paths (default: <out_dir>_path)",
    )
    parser.add_argument(
        "--out_csv",
        default=None,
        help="Output metadata CSV path (default: outputs/metadata_<out_dir>.csv)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N rows (for testing / resuming)",
    )
    args = parser.parse_args()

    # Derive defaults from --out_dir when not explicitly set
    if args.out_col is None:
        args.out_col = f"{args.out_dir}_path"
    if args.out_csv is None:
        args.out_csv = os.path.join("outputs", f"metadata_{args.out_dir}.csv")

    # ------------------------------------------------------------------
    # 1.  Load metadata (image_id kept as str to preserve leading zeros)
    # ------------------------------------------------------------------
    meta_path = os.path.join(ROOT, args.input)
    df = pd.read_csv(meta_path, dtype={"image_id": str})
    if args.limit is not None:
        df = df.head(args.limit)

    print(f"[enhance] Input:   {meta_path}  ({len(df)} rows)")
    print(f"[enhance] Source:  {args.src_col}  →  outputs/{args.out_dir}/…")

    # ------------------------------------------------------------------
    # 2.  Build output-path column
    # ------------------------------------------------------------------
    df[args.out_col] = df.apply(
        lambda r: os.path.join(
            "outputs", args.out_dir, r["split"], r["source_label"],
            os.path.basename(r[args.src_col]),
        ),
        axis=1,
    )

    # ------------------------------------------------------------------
    # 3.  Initialise GFPGAN restorer (GPU)
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = os.path.join(ROOT, "weights", "GFPGANv1.4.pth")
    restorer = GFPGANer(
        model_path=model_path,
        upscale=1,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
        device=device,
    )
    print(f"[enhance] GFPGAN loaded on {device}")

    # ------------------------------------------------------------------
    # 4.  Process images
    # ------------------------------------------------------------------
    skipped = 0
    processed = 0
    errors = 0
    t0 = time.time()

    for idx, row in df.iterrows():
        out_path = os.path.join(ROOT, row[args.out_col])

        # Skip if output already exists (resume-friendly)
        if os.path.isfile(out_path):
            skipped += 1
            continue

        src_path = os.path.join(ROOT, row[args.src_col])
        img = cv2.imread(src_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"  [WARN] cannot read {src_path}")
            errors += 1
            continue

        orig_h, orig_w = img.shape[:2]

        # Resize to 512x512 (GFPGAN native resolution)
        img_512 = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LANCZOS4)

        # Enhance – with has_aligned=True the restored full image is None,
        # so we take the first (and only) restored face instead.
        _, restored_faces, _ = restorer.enhance(
            img_512, has_aligned=True, paste_back=True,
        )
        output = restored_faces[0]

        # Resize back to original size
        output = cv2.resize(output, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)

        # Save
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, output)
        processed += 1

        if processed % 100 == 0:
            elapsed = time.time() - t0
            print(f"  [enhance] {processed} done, {skipped} skipped, "
                  f"{elapsed:.1f}s elapsed")

    elapsed = time.time() - t0
    print(f"[enhance] Finished: {processed} enhanced, {skipped} skipped, "
          f"{errors} errors, {elapsed:.1f}s")

    # ------------------------------------------------------------------
    # 5.  Save output metadata CSV (original input CSV is untouched)
    # ------------------------------------------------------------------
    out_csv = os.path.join(ROOT, args.out_csv)
    df.to_csv(out_csv, index=False)
    print(f"[enhance] Saved {out_csv}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
