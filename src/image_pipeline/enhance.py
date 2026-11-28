"""Module 2 – GFPGAN face enhancement.

Reads a metadata CSV, enhances every image found in --src_col with
GFPGANv1.4, saves results under --out_dir, and writes a new metadata
CSV with the added output-path column.

Default mode (no extra args):
    reads  data/image/outputs/metadata.csv        (src_col = deg_path)
    writes data/image/outputs/enh/{split}/{label}/
    saves  data/image/outputs/metadata_enh.csv    (adds enh_path)

Second-pass mode (double enhancement):
    --input  data/image/outputs/metadata_enh.csv
    --src_col enh_path
    --out_dir enh2
    --out_col enh2_path
    --out_csv data/image/outputs/metadata_enh2.csv
"""

import argparse
import os
import time
from pathlib import Path

import cv2
import pandas as pd
import torch
from gfpgan import GFPGANer

try:
    from .config import (
        GFPGAN_DIR,
        GFPGAN_MODEL_PATH,
        META_CSV,
        OUTPUT_ROOT,
        PROJECT_ROOT,
        SOURCE_ROOT,
    )
except ImportError:
    from config import (
        GFPGAN_DIR,
        GFPGAN_MODEL_PATH,
        META_CSV,
        OUTPUT_ROOT,
        PROJECT_ROOT,
        SOURCE_ROOT,
    )


def resolve_project_path(raw_path: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT, remapping legacy outputs/ and data/real_vs_fake/ prefixes."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    candidate = PROJECT_ROOT / p
    if candidate.exists():
        return candidate
    posix = p.as_posix()
    if posix.startswith("outputs/"):
        return OUTPUT_ROOT / posix.removeprefix("outputs/")
    if posix.startswith("data/real_vs_fake/"):
        return SOURCE_ROOT / posix.removeprefix("data/")
    return candidate


def main():
    parser = argparse.ArgumentParser(
        description="Enhance faces with GFPGAN (supports multiple passes)"
    )
    parser.add_argument(
        "--input",
        default=str(META_CSV.relative_to(PROJECT_ROOT)),
        help=f"Input metadata CSV (default: {META_CSV.relative_to(PROJECT_ROOT)})",
    )
    parser.add_argument(
        "--src_col",
        default="deg_path",
        help="Column name that contains the source image paths (default: deg_path)",
    )
    parser.add_argument(
        "--out_dir",
        default="enh",
        help="Sub-directory under data/image/outputs/ for enhanced images (default: enh)",
    )
    parser.add_argument(
        "--out_col",
        default=None,
        help="Column name for the output paths (default: <out_dir>_path)",
    )
    parser.add_argument(
        "--out_csv",
        default=None,
        help="Output metadata CSV path (default: data/image/outputs/metadata_<out_dir>.csv)",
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
        args.out_csv = str((OUTPUT_ROOT / f"metadata_{args.out_dir}.csv").relative_to(PROJECT_ROOT))

    # ------------------------------------------------------------------
    # 1.  Load metadata (image_id kept as str to preserve leading zeros)
    # ------------------------------------------------------------------
    meta_path = resolve_project_path(args.input)
    df = pd.read_csv(meta_path, dtype={"image_id": str})
    if args.limit is not None:
        df = df.head(args.limit)

    out_rel_root = OUTPUT_ROOT.relative_to(PROJECT_ROOT)
    print(f"[enhance] Input:   {meta_path}  ({len(df)} rows)")
    print(f"[enhance] Source:  {args.src_col}  →  {out_rel_root}/{args.out_dir}/…")

    # ------------------------------------------------------------------
    # 2.  Build output-path column
    # ------------------------------------------------------------------
    df[args.out_col] = df.apply(
        lambda r: (
            out_rel_root / args.out_dir / str(r["split"]) / str(r["source_label"])
            / os.path.basename(str(r[args.src_col]))
        ).as_posix(),
        axis=1,
    )

    # ------------------------------------------------------------------
    # 3.  Initialise GFPGAN restorer (GPU)
    # ------------------------------------------------------------------
    # Ensure GFPGAN/facexlib resolve relative gfpgan/weights from PROJECT_ROOT
    os.chdir(PROJECT_ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    restorer = GFPGANer(
        model_path=str(GFPGAN_MODEL_PATH),
        upscale=1,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
        device=device,
    )
    print(f"[enhance] GFPGAN loaded on {device} (model: {GFPGAN_MODEL_PATH}, cache: {GFPGAN_DIR})")

    # ------------------------------------------------------------------
    # 4.  Process images
    # ------------------------------------------------------------------
    skipped = 0
    processed = 0
    errors = 0
    t0 = time.time()

    for _, row in df.iterrows():
        out_path = resolve_project_path(row[args.out_col])

        # Skip if output already exists (resume-friendly)
        if out_path.is_file():
            skipped += 1
            continue

        src_path = resolve_project_path(row[args.src_col])
        img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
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
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), output)
        processed += 1

        if processed % 100 == 0:
            elapsed = time.time() - t0
            print(
                f"  [enhance] {processed} done, {skipped} skipped, "
                f"{elapsed:.1f}s elapsed"
            )

    elapsed = time.time() - t0
    print(
        f"[enhance] Finished: {processed} enhanced, {skipped} skipped, "
        f"{errors} errors, {elapsed:.1f}s"
    )

    # ------------------------------------------------------------------
    # 5.  Save output metadata CSV (original input CSV is untouched)
    # ------------------------------------------------------------------
    out_csv = resolve_project_path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[enhance] Saved {out_csv}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
