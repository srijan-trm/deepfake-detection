"""Build leakage-free v2 FF++ c23 splits (data/v2/splits.json and data/v2/manifest_v2.csv).

Usage:
  python -m scripts.build_splits --smoke
  python -m scripts.build_splits
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.splits import build_v2_splits


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Validate FF++ c23 videos and build leakage-free v2 splits.")
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw/ff_c23"))
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: data/v2, or data/v2/smoke with --smoke)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--min-frames", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--speed-mode", action="store_true", help="Use the existing 300-pair subset only with a fresh 70/15/15 split.")
    ap.add_argument("--pair-subset-csv", type=Path, default=Path("data/faces/index.csv"), help="CSV with pair_id column defining the 300-pair subset.")
    ap.add_argument("--smoke", action="store_true", help="Run on 20 pairs only into data/v2/smoke.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir or (Path("data/v2/smoke") if args.smoke else Path("data/v2"))
    max_pairs = 20 if args.smoke else 0
    allowed_pair_ids: set[str] | None = None
    if args.speed_mode and args.pair_subset_csv.is_file():
        allowed_pair_ids = set(pd.read_csv(args.pair_subset_csv)["pair_id"].astype(str).unique())

    log_dir = Path("runs/v2/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / ("build_splits_smoke.log" if args.smoke else "build_splits.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_file, mode="w"), logging.StreamHandler()],
    )

    logging.info("Building v2 splits from %s -> %s (seed=%d, min_frames=%d, speed_mode=%s, smoke=%s)",
                 args.raw_dir, out_dir, args.seed, args.min_frames, args.speed_mode, args.smoke)

    manifest_df, meta = build_v2_splits(
        raw_dir=args.raw_dir,
        out_dir=out_dir,
        seed=args.seed,
        min_frames=args.min_frames,
        max_pairs=max_pairs,
        allowed_pair_ids=allowed_pair_ids,
        workers=args.workers,
    )

    print("\n=== v2 Split Summary ===")
    print(f"Split method: {meta['split_method']} (seed={meta['seed']})")
    print(f"Pairs: discovered={meta['total_discovered_pairs']}, valid={meta['valid_pairs']}, dropped={meta['dropped_pairs_count']}")
    print(f"Bad videos logged: {meta['bad_videos_count']} -> {out_dir / 'bad_videos.txt'}")
    print("\nPairs per split:", meta["counts_pairs_per_split"])
    print("\nVideos per split and class:")
    print(manifest_df.groupby(["split", "label"]).size().unstack(fill_value=0))
    print(f"\nWrote {out_dir / 'splits.json'} and {out_dir / 'manifest_v2.csv'}")


if __name__ == "__main__":
    main()
