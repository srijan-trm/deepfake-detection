#!/usr/bin/env python3
"""Train-only exploratory signal diagnostic (severity breakdown + GFPGAN weight sweep).

No model training is performed and the val/test splits and main cache are never modified.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import pairs  # noqa: E402

SEVERITY_ORDER = ("none", "mild", "medium", "strong")
WEIGHT_SWEEP = (0.3, 0.5, 0.7, 1.0)
GFPGAN_WEIGHTS = PROJECT_ROOT / "weights" / "GFPGANv1.4.pth"


def summarize_real_vs_fake_signal(df_sub: pd.DataFrame) -> dict[str, Any]:
    """Compute REAL/FAKE mean, sample std (ddof=1), AUC (FAKE=1), and direction-agnostic sep AUC."""
    real_df = df_sub[df_sub["label"] == "REAL"]
    fake_df = df_sub[df_sub["label"] == "FAKE"]
    y = (df_sub["label"] == "FAKE").astype(int).to_numpy()

    psnr_all = df_sub["psnr_d_e"].astype(float).to_numpy()
    ssim_all = df_sub["ssim_d_e"].astype(float).to_numpy()
    psnr_real = real_df["psnr_d_e"].astype(float).to_numpy()
    psnr_fake = fake_df["psnr_d_e"].astype(float).to_numpy()
    ssim_real = real_df["ssim_d_e"].astype(float).to_numpy()
    ssim_fake = fake_df["ssim_d_e"].astype(float).to_numpy()

    psnr_auc = float(roc_auc_score(y, psnr_all))
    ssim_auc = float(roc_auc_score(y, ssim_all))

    return {
        "n_total": int(len(df_sub)),
        "n_real": int(len(real_df)),
        "n_fake": int(len(fake_df)),
        "psnr_real_mean": round(float(np.mean(psnr_real)), 4),
        "psnr_real_std": round(float(np.std(psnr_real, ddof=1)), 4),
        "psnr_fake_mean": round(float(np.mean(psnr_fake)), 4),
        "psnr_fake_std": round(float(np.std(psnr_fake, ddof=1)), 4),
        "psnr_auc": round(psnr_auc, 4),
        "psnr_sep_auc": round(max(psnr_auc, 1.0 - psnr_auc), 4),
        "ssim_real_mean": round(float(np.mean(ssim_real)), 6),
        "ssim_real_std": round(float(np.std(ssim_real, ddof=1)), 6),
        "ssim_fake_mean": round(float(np.mean(ssim_fake)), 6),
        "ssim_fake_std": round(float(np.std(ssim_fake, ddof=1)), 6),
        "ssim_auc": round(ssim_auc, 4),
        "ssim_sep_auc": round(max(ssim_auc, 1.0 - ssim_auc), 4),
    }


def compute_severity_signal(train_u0: pd.DataFrame, out_json: Path) -> dict[str, Any]:
    """Compute PSNR(d,e) and SSIM(d,e) REAL-vs-FAKE signal per severity on train (u=0)."""
    assert (train_u0["split"] == "train").all(), "Only train split may be inspected."
    assert (train_u0["u"].astype(int) == 0).all(), "Only u=0 rows expected."

    per_severity: dict[str, Any] = {}
    for sev in SEVERITY_ORDER:
        sub = train_u0[train_u0["severity"] == sev]
        per_severity[sev] = summarize_real_vs_fake_signal(sub)

    payload = {
        "note": "Exploratory train-split signal diagnostic (u=0 only, std uses ddof=1); not a deepfake evaluation metric.",
        "split": "train",
        "u": 0,
        "positive_class_for_auc": "FAKE",
        "by_severity": per_severity,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_weight_sweep(
    train_u0: pd.DataFrame,
    out_dir: Path,
    n_per_class: int = 150,
    seed: int = 2026,
    use_fp16: bool = True,
) -> dict[str, Any]:
    """Recompute e=E(d) at GFPGAN weights [0.3, 0.5, 0.7, 1.0] on 300 fixed train medium crops (u=0)."""
    med = train_u0[train_u0["severity"] == "medium"].copy()
    med = med.sort_values(["video_id", "crop_idx", "path_d"]).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    real_pool = med[med["label"] == "REAL"].reset_index(drop=True)
    fake_pool = med[med["label"] == "FAKE"].reset_index(drop=True)
    assert len(real_pool) >= n_per_class and len(fake_pool) >= n_per_class

    real_idx = np.sort(rng.choice(len(real_pool), size=n_per_class, replace=False))
    fake_idx = np.sort(rng.choice(len(fake_pool), size=n_per_class, replace=False))
    sample_df = pd.concat([real_pool.iloc[real_idx], fake_pool.iloc[fake_idx]], ignore_index=True)

    assert (sample_df["split"] == "train").all()
    assert (sample_df["u"].astype(int) == 0).all()
    assert (sample_df["severity"] == "medium").all()
    assert sample_df["path_d"].str.startswith("data/v2/cache/train/").all()

    out_dir.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(out_dir / "sampled_300_crops.csv", index=False)

    d_images: list[np.ndarray] = []
    for p_rel in sample_df["path_d"]:
        d_images.append(pairs.load_png_rgb(PROJECT_ROOT / p_rel))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    restorer = pairs.create_gfpgan_restorer(GFPGAN_WEIGHTS, device)

    per_crop_rows: list[dict[str, Any]] = []
    by_weight: dict[str, Any] = {}

    for w in WEIGHT_SWEEP:
        t0 = time.perf_counter()
        w_rows: list[dict[str, Any]] = []
        fail_count = 0
        for row, d_rgb in zip(sample_df.itertuples(index=False), d_images):
            e_rgb, ok, err = pairs.enhance_rgb(d_rgb, restorer, weight=float(w), use_fp16=use_fp16)
            if not ok or e_rgb is None:
                fail_count += 1
                w_rows.append(
                    {
                        "weight": float(w),
                        "video_id": row.video_id,
                        "pair_id": row.pair_id,
                        "label": row.label,
                        "crop_idx": int(row.crop_idx),
                        "path_d": row.path_d,
                        "enh_ok": False,
                        "err": err,
                        "psnr_d_e": None,
                        "ssim_d_e": None,
                    }
                )
                continue
            psnr_val, ssim_val = pairs.compute_psnr_ssim(d_rgb, e_rgb)
            w_rows.append(
                {
                    "weight": float(w),
                    "video_id": row.video_id,
                    "pair_id": row.pair_id,
                    "label": row.label,
                    "crop_idx": int(row.crop_idx),
                    "path_d": row.path_d,
                    "enh_ok": True,
                    "err": None,
                    "psnr_d_e": round(psnr_val, 4),
                    "ssim_d_e": round(ssim_val, 6),
                }
            )
        per_crop_rows.extend(w_rows)
        valid_sub = pd.DataFrame([r for r in w_rows if r["enh_ok"]])
        summary = summarize_real_vs_fake_signal(valid_sub)
        summary["weight"] = float(w)
        summary["enh_fail_count"] = int(fail_count)
        summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        by_weight[f"{w:.1f}"] = summary

    pd.DataFrame(per_crop_rows).to_csv(out_dir / "weight_sweep_per_crop.csv", index=False)

    cached_baseline = summarize_real_vs_fake_signal(sample_df)
    cached_baseline["note"] = "Original cached metrics on the exact same 300 sampled crops (default weight=0.3)"

    payload = {
        "note": "GFPGAN weight sweep on 300 fixed train medium crops (u=0, 150 REAL + 150 FAKE) using src/pairs.py 512-resize path.",
        "split": "train",
        "severity": "medium",
        "u": 0,
        "seed": seed,
        "n_per_class": n_per_class,
        "use_fp16": use_fp16,
        "cached_300_baseline": cached_baseline,
        "by_weight": by_weight,
    }
    (out_dir / "weight_sweep_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Run train-only severity signal breakdown and GFPGAN weight sweep.")
    ap.add_argument("--cache-manifest", type=Path, default=PROJECT_ROOT / "data" / "v2" / "cache" / "cache_manifest.csv")
    ap.add_argument("--severity-out", type=Path, default=PROJECT_ROOT / "runs" / "v2" / "severity_signal.json")
    ap.add_argument("--sweep-dir", type=Path, default=PROJECT_ROOT / "runs" / "v2" / "tmp_weight_sweep")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.cache_manifest, dtype={"pair_id": str})
    train_u0 = df[(df["split"] == "train") & (df["u"].astype(int) == 0) & (df["enh_ok"] == True)].copy()

    sev_report = compute_severity_signal(train_u0, args.severity_out)
    sweep_report = run_weight_sweep(
        train_u0,
        out_dir=args.sweep_dir,
        n_per_class=150,
        seed=args.seed,
        use_fp16=not args.no_fp16,
    )

    print("=== 1. Train Cache Severity Signal (u=0) ===")
    for sev in SEVERITY_ORDER:
        s = sev_report["by_severity"][sev]
        print(
            f"{sev:<7} n={s['n_total']:>4} (R={s['n_real']},F={s['n_fake']}) | "
            f"PSNR R={s['psnr_real_mean']:.2f}±{s['psnr_real_std']:.2f} F={s['psnr_fake_mean']:.2f}±{s['psnr_fake_std']:.2f} AUC={s['psnr_auc']:.4f} (sep={s['psnr_sep_auc']:.4f}) | "
            f"SSIM R={s['ssim_real_mean']:.4f}±{s['ssim_real_std']:.4f} F={s['ssim_fake_mean']:.4f}±{s['ssim_fake_std']:.4f} AUC={s['ssim_auc']:.4f} (sep={s['ssim_sep_auc']:.4f})"
        )

    print("\n=== 2. GFPGAN Weight Sweep on 300 Train Medium Crops (u=0) ===")
    for w_key, s in sweep_report["by_weight"].items():
        print(
            f"w={w_key:<4} n={s['n_total']} fails={s['enh_fail_count']} ({s['elapsed_sec']}s) | "
            f"PSNR R={s['psnr_real_mean']:.2f}±{s['psnr_real_std']:.2f} F={s['psnr_fake_mean']:.2f}±{s['psnr_fake_std']:.2f} AUC={s['psnr_auc']:.4f} (sep={s['psnr_sep_auc']:.4f}) | "
            f"SSIM R={s['ssim_real_mean']:.4f}±{s['ssim_real_std']:.4f} F={s['ssim_fake_mean']:.4f}±{s['ssim_fake_std']:.4f} AUC={s['ssim_auc']:.4f} (sep={s['ssim_sep_auc']:.4f})"
        )


if __name__ == "__main__":
    main()
