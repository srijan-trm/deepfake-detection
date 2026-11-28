#!/usr/bin/env python3
"""Module 1 — Data preparation: sample, degrade, and catalogue images."""

import argparse
import csv
import os
import random
from pathlib import Path

import cv2
from tqdm import tqdm

try:
    from .config import DATA_ROOT, DEG_ROOT, META_CSV, OUTPUT_ROOT, PROJECT_ROOT
    from .degrade import degrade
except ImportError:
    from config import DATA_ROOT, DEG_ROOT, META_CSV, OUTPUT_ROOT, PROJECT_ROOT
    from degrade import degrade

SPLITS = ["train", "valid", "test"]
LABELS = ["real", "fake"]

FULL_COUNTS = {"train": 1050, "valid": 225, "test": 225}
TEST_COUNTS = {"train": 4, "valid": 3, "test": 3}  # per class → 20 total

SEED = 42


# ── helpers ──────────────────────────────────────────────────────────────────
def list_images(split: str, label: str) -> list[str]:
    """Return sorted list of image filenames in a split/label directory."""
    src_dir = DATA_ROOT / split / label
    return sorted(
        f for f in os.listdir(src_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )


def process_image(src_path: Path, dst_path: Path) -> None:
    """Load an image, degrade it, and save the result."""
    img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to load {src_path}")
    degraded = degrade(img)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_path), degraded)


# ── main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare degraded image dataset.")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Quick test run with 20 images total.",
    )
    args = parser.parse_args()

    counts = TEST_COUNTS if args.test else FULL_COUNTS
    random.seed(SEED)

    rows: list[dict] = []

    for split in SPLITS:
        for label in LABELS:
            filenames = list_images(split, label)
            n = counts[split]
            sampled = random.sample(filenames, n)

            desc = f"{split}/{label}"
            for fname in tqdm(sampled, desc=desc, unit="img"):
                src = DATA_ROOT / split / label / fname
                dst = DEG_ROOT / split / label / fname
                process_image(src, dst)

                image_id = Path(fname).stem
                rows.append(
                    {
                        "image_id": image_id,
                        "orig_path": src.relative_to(PROJECT_ROOT).as_posix(),
                        "deg_path": dst.relative_to(PROJECT_ROOT).as_posix(),
                        "source_label": label,
                        "split": split,
                    }
                )

    # Write metadata CSV.
    # NOTE: image_id contains leading zeros (e.g. "02274"). Downstream code
    # must read with:  pd.read_csv("data/image/outputs/metadata.csv", dtype=str)
    META_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(META_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_id", "orig_path", "deg_path", "source_label", "split"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✓ Wrote {len(rows)} rows to {META_CSV}")
    print(f"  Degraded images in {DEG_ROOT}/")


if __name__ == "__main__":
    main()
