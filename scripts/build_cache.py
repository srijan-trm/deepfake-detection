"""Build v2 degraded/enhanced PNG crop cache, run signal diagnostic, and render sanity pairs.

Single source of truth: imports cropping, D, E, U, and build_pair from src/pairs.py.

Usage:
  python -m scripts.build_cache --benchmark-only
  python -m scripts.build_cache --smoke
  python -m scripts.build_cache --speed-mode
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from facexlib.detection import init_detection_model
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from src.pairs import (
    CROP_MARGIN,
    CROP_SIZE,
    build_pair,
    create_gfpgan_restorer,
    crop_square_face_rgb,
    extract_crops_from_video,
    load_png_rgb,
    make_sample_seed,
    sample_frame_indices,
    save_png_rgb,
    select_largest_face,
)


LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GFPGAN_WEIGHTS = PROJECT_ROOT / "weights" / "GFPGANv1.4.pth"

MANIFEST_COLUMNS = [
    "path_d",
    "path_e",
    "video_id",
    "pair_id",
    "split",
    "label",
    "class3",
    "crop_idx",
    "severity",
    "u",
    "upstream_enhancer",
    "enh_ok",
    "psnr_d_e",
    "ssim_d_e",
    "degrade_params_json",
    "path_e2",
    "enh2_ok",
]

TRAIN_SEVERITIES = ["none", "mild", "medium", "strong"]
TRAIN_SEVERITY_PROBS = [0.2, 0.4, 0.3, 0.1]


def derive_class3(label: str, u: int) -> str:
    if label == "FAKE":
        return "FAKE"
    return "ENHANCED-REAL" if int(u) == 1 else "REAL"


def sample_train_assignment(video_id: str, crop_idx: int, variant_idx: int) -> tuple[str, str, int]:
    """Deterministically assign (variant_name, severity, u) for a training crop."""
    variant_name = f"tr{variant_idx}"
    seed = make_sample_seed(video_id, crop_idx, f"assign_{variant_name}")
    rng = np.random.default_rng(seed)
    severity = str(rng.choice(TRAIN_SEVERITIES, p=TRAIN_SEVERITY_PROBS))
    u = int(rng.random() < 0.3)
    return variant_name, severity, u


def get_variant_specs(split: str, speed_mode: bool, train_variants: int) -> list[tuple[str, str, int, bool]]:
    """Return list of (variant_name, severity, u, compute_enh2) for a given split."""
    if split == "train":
        return [("tr_pending", "", -1, False)] * train_variants
    if speed_mode:
        return [
            ("mild_u0", "mild", 0, False),
            ("mild_u1", "mild", 1, False),
        ]
    return [
        ("none_u0", "none", 0, False),
        ("mild_u0", "mild", 0, True),
        ("medium_u0", "medium", 0, False),
        ("strong_u0", "strong", 0, False),
        ("mild_u1", "mild", 1, False),
    ]


def run_benchmark(
    manifest_df: pd.DataFrame,
    raw_dir: Path,
    detector,
    restorer,
    num_bench_crops: int = 50,
    train_crops: int = 6,
    eval_crops: int = 6,
    train_variants: int = 1,
    speed_mode: bool = True,
    use_fp16: bool = True,
) -> dict:
    """Measure face detection + D/U/E throughput on num_bench_crops crops and estimate total cache time."""
    t_det_total = 0.0
    t_gfpgan_total = 0.0
    gfpgan_calls = 0
    gfpgan_ok = 0
    crops_tested = 0

    for row in manifest_df.itertuples(index=False):
        if crops_tested >= num_bench_crops:
            break
        vpath = raw_dir / str(row.path)
        t0 = time.perf_counter()
        crops = extract_crops_from_video(vpath, detector, num_crops=6)
        t_det_total += time.perf_counter() - t0
        for c in crops:
            if crops_tested >= num_bench_crops:
                break
            u = 1 if (crops_tested % 3 == 0) else 0
            t1 = time.perf_counter()
            res = build_pair(
                x_rgb=c["x_rgb"],
                video_id=str(row.video_id),
                crop_idx=int(c["crop_idx"]),
                variant="bench",
                severity="mild",
                u=u,
                restorer=restorer,
                use_fp16=use_fp16,
                compute_enh2=False,
            )
            t_gfpgan_total += time.perf_counter() - t1
            calls_here = 2 if u == 1 else 1
            gfpgan_calls += calls_here
            if res["enh_ok"]:
                gfpgan_ok += 1
            crops_tested += 1

    sec_per_gfpgan_call = t_gfpgan_total / max(1, gfpgan_calls)
    sec_per_crop_det = t_det_total / max(1, crops_tested)

    n_train = int((manifest_df["split"] == "train").sum())
    n_val = int((manifest_df["split"] == "val").sum())
    n_test = int((manifest_df["split"] == "test").sum())

    total_train_crops = n_train * train_crops
    total_eval_crops = (n_val + n_test) * eval_crops
    if speed_mode:
        # Train: 1 variant, 0.3 upstream + 1.0 E(d) = 1.3 calls/crop
        # Val/test: mild u=0 (1 call) + mild u=1 (2 calls) = 3 calls/crop
        est_gfpgan_calls = total_train_crops * train_variants * 1.3 + total_eval_crops * 3.0
    else:
        # Full: train 2 variants * 1.3, val/test 5 variants + enh2 + u=1 = 7 calls/crop
        est_gfpgan_calls = total_train_crops * train_variants * 1.3 + total_eval_crops * 7.0

    est_det_sec = (total_train_crops + total_eval_crops) * sec_per_crop_det
    est_gfpgan_sec = est_gfpgan_calls * sec_per_gfpgan_call
    est_total_min = (est_det_sec + est_gfpgan_sec) / 60.0

    return {
        "crops_tested": crops_tested,
        "gfpgan_calls_measured": gfpgan_calls,
        "enh_ok_count": gfpgan_ok,
        "sec_per_gfpgan_call": round(sec_per_gfpgan_call, 4),
        "sec_per_crop_detection": round(sec_per_crop_det, 4),
        "estimated_total_gfpgan_calls": int(round(est_gfpgan_calls)),
        "estimated_total_minutes": round(est_total_min, 2),
        "config": {
            "n_train_videos": n_train,
            "n_val_videos": n_val,
            "n_test_videos": n_test,
            "train_crops": train_crops,
            "eval_crops": eval_crops,
            "train_variants": train_variants,
            "speed_mode": speed_mode,
            "use_fp16": use_fp16,
        },
    }


def compute_failure_report(attempts_df: pd.DataFrame) -> dict:
    """Compute enhancement failure stats per split, class, and severity, and check 2pp diff rule."""
    if len(attempts_df) == 0:
        return {"total_attempts": 0, "max_real_fake_diff_pp": 0.0, "stop_triggered": False, "breakdown": []}

    attempts_df = attempts_df.copy()
    attempts_df["enh_ok_bool"] = attempts_df["enh_ok"].astype(str).str.lower().isin(["true", "1"])

    breakdown = []
    max_diff_pp = 0.0
    stop_reasons = []

    for (sp, sev), grp in attempts_df.groupby(["split", "severity"], sort=True):
        by_lbl = {}
        for lbl in ("REAL", "FAKE"):
            sub = grp[grp["label"] == lbl]
            n_att = int(len(sub))
            n_fail = int((~sub["enh_ok_bool"]).sum())
            rate = (n_fail / n_att) if n_att > 0 else 0.0
            by_lbl[lbl] = {"attempts": n_att, "failures": n_fail, "fail_rate": round(rate, 6)}

        diff_pp = abs(by_lbl["REAL"]["fail_rate"] - by_lbl["FAKE"]["fail_rate"]) * 100.0
        max_diff_pp = max(max_diff_pp, diff_pp)
        if diff_pp > 2.0:
            stop_reasons.append(
                f"split={sp}, severity={sev}: REAL fail={by_lbl['REAL']['fail_rate']*100:.2f}% "
                f"vs FAKE fail={by_lbl['FAKE']['fail_rate']*100:.2f}% (diff={diff_pp:.2f}pp > 2.0pp)"
            )
        breakdown.append(
            {
                "split": sp,
                "severity": sev,
                "REAL": by_lbl["REAL"],
                "FAKE": by_lbl["FAKE"],
                "diff_pp": round(diff_pp, 4),
            }
        )

    dropped = attempts_df[~attempts_df["enh_ok_bool"]]
    dropped_samples = dropped[["video_id", "pair_id", "split", "label", "crop_idx", "severity", "u"]].to_dict("records")

    return {
        "total_attempts": int(len(attempts_df)),
        "total_valid": int(attempts_df["enh_ok_bool"].sum()),
        "total_dropped": int((~attempts_df["enh_ok_bool"]).sum()),
        "max_real_fake_diff_pp": round(max_diff_pp, 4),
        "stop_triggered": len(stop_reasons) > 0,
        "stop_reasons": stop_reasons,
        "breakdown": breakdown,
        "dropped_samples": dropped_samples[:200],
    }


def run_signal_diagnostic(valid_df: pd.DataFrame, out_json: Path, out_fig: Path) -> dict:
    """Compute exploratory PSNR(d,e) and SSIM(d,e) distributions and single-feature AUCs on TRAIN."""
    tr = valid_df[valid_df["split"] == "train"].copy()
    tr["psnr_d_e"] = tr["psnr_d_e"].astype(float)
    tr["ssim_d_e"] = tr["ssim_d_e"].astype(float)
    tr["u"] = tr["u"].astype(int)

    def _auc_pair(df_sub: pd.DataFrame, pos_mask: np.ndarray, name: str) -> dict:
        if len(df_sub) < 4 or pos_mask.sum() == 0 or (~pos_mask).sum() == 0:
            return {"n_total": int(len(df_sub)), "n_pos": int(pos_mask.sum()), "n_neg": int((~pos_mask).sum()), "note": "insufficient_classes"}
        y = pos_mask.astype(int)
        psnr_vals = df_sub["psnr_d_e"].to_numpy()
        ssim_vals = df_sub["ssim_d_e"].to_numpy()
        auc_psnr = float(roc_auc_score(y, psnr_vals))
        auc_ssim = float(roc_auc_score(y, ssim_vals))
        # Also record direction-agnostic separability max(auc, 1-auc)
        return {
            "comparison": name,
            "n_total": int(len(df_sub)),
            "n_pos": int(pos_mask.sum()),
            "n_neg": int((~pos_mask).sum()),
            "psnr_pos_mean": round(float(psnr_vals[pos_mask].mean()), 4),
            "psnr_neg_mean": round(float(psnr_vals[~pos_mask].mean()), 4),
            "psnr_auc": round(auc_psnr, 4),
            "psnr_sep_auc": round(max(auc_psnr, 1.0 - auc_psnr), 4),
            "ssim_pos_mean": round(float(ssim_vals[pos_mask].mean()), 6),
            "ssim_neg_mean": round(float(ssim_vals[~pos_mask].mean()), 6),
            "ssim_auc": round(auc_ssim, 4),
            "ssim_sep_auc": round(max(auc_ssim, 1.0 - ssim_ssim if False else auc_ssim), 4),
        }

    # Fix max(auc, 1-auc) cleanly
    def _summarize(df_sub: pd.DataFrame, pos_mask: np.ndarray, name: str) -> dict:
        d = _auc_pair(df_sub, pos_mask, name)
        if "ssim_auc" in d:
            d["ssim_sep_auc"] = round(max(d["ssim_auc"], 1.0 - d["ssim_auc"]), 4)
        return d

    tr_mild = tr[tr["severity"] == "mild"]
    real_vs_fake_mild = _summarize(tr_mild, (tr_mild["label"] == "FAKE").to_numpy(), "train_mild_FAKE_vs_REAL")

    tr_real_mild = tr_mild[tr_mild["label"] == "REAL"]
    u1_vs_u0_real_mild = _summarize(tr_real_mild, (tr_real_mild["u"] == 1).to_numpy(), "train_mild_REAL_u1_vs_u0")

    tr_real_all = tr[tr["label"] == "REAL"]
    u1_vs_u0_real_all = _summarize(tr_real_all, (tr_real_all["u"] == 1).to_numpy(), "train_all_REAL_u1_vs_u0")

    report = {
        "note": "Exploratory train-split signal diagnostic only; not a deepfake detection evaluation metric.",
        "train_mild_real_vs_fake": real_vs_fake_mild,
        "train_mild_real_u1_vs_u0": u1_vs_u0_real_mild,
        "train_all_real_u1_vs_u0": u1_vs_u0_real_all,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Plot histograms
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, metric, title in [
        (axes[0, 0], "psnr_d_e", f"Train Mild: REAL vs FAKE PSNR (AUC={real_vs_fake_mild.get('psnr_auc', 'NA')})"),
        (axes[0, 1], "ssim_d_e", f"Train Mild: REAL vs FAKE SSIM (AUC={real_vs_fake_mild.get('ssim_auc', 'NA')})"),
    ]:
        r_vals = tr_mild[tr_mild["label"] == "REAL"][metric]
        f_vals = tr_mild[tr_mild["label"] == "FAKE"][metric]
        ax.hist(r_vals, bins=30, alpha=0.6, label=f"REAL (n={len(r_vals)})", density=True)
        ax.hist(f_vals, bins=30, alpha=0.6, label=f"FAKE (n={len(f_vals)})", density=True)
        ax.set_title(title, fontsize=10)
        ax.legend()

    for ax, metric, title in [
        (axes[1, 0], "psnr_d_e", f"Train Mild REAL: u=0 vs u=1 PSNR (AUC={u1_vs_u0_real_mild.get('psnr_auc', 'NA')})"),
        (axes[1, 1], "ssim_d_e", f"Train Mild REAL: u=0 vs u=1 SSIM (AUC={u1_vs_u0_real_mild.get('ssim_auc', 'NA')})"),
    ]:
        u0_vals = tr_real_mild[tr_real_mild["u"] == 0][metric]
        u1_vals = tr_real_mild[tr_real_mild["u"] == 1][metric]
        ax.hist(u0_vals, bins=25, alpha=0.6, label=f"u=0 (n={len(u0_vals)})", density=True)
        ax.hist(u1_vals, bins=25, alpha=0.6, label=f"u=1 (n={len(u1_vals)})", density=True)
        ax.set_title(title, fontsize=10)
        ax.legend()

    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    return report


def render_sanity_pairs(
    valid_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    raw_dir: Path,
    detector,
    restorer,
    out_path: Path,
    num_crops_train: int = 6,
    use_fp16: bool = True,
) -> None:
    """Render sanity grid (x | x' | d | e | |e-d|*5) for 5 real, 5 fake, 5 u=1 real, and 5 per severity."""
    tr = valid_df[valid_df["split"] == "train"].copy()
    tr["u"] = tr["u"].astype(int)
    vid_path_map = manifest_df.set_index("video_id")["path"].to_dict()

    groups = [
        ("REAL (u=0)", tr[(tr["label"] == "REAL") & (tr["u"] == 0)].head(5)),
        ("FAKE", tr[tr["label"] == "FAKE"].head(5)),
        ("REAL (u=1)", tr[(tr["label"] == "REAL") & (tr["u"] == 1)].head(5)),
    ]
    for sev in TRAIN_SEVERITIES:
        groups.append((f"severity={sev}", tr[tr["severity"] == sev].head(5)))

    rows_data = []
    for grp_name, gdf in groups:
        for r in gdf.itertuples(index=False):
            rel = vid_path_map.get(str(r.video_id))
            if rel is None:
                continue
            cap = cv2.VideoCapture(str(raw_dir / rel))
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            indices = sample_frame_indices(fc, num_crops_train)
            if int(r.crop_idx) >= len(indices):
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(indices[int(r.crop_idx)]))
            ok, frame_bgr = cap.read()
            cap.release()
            if not ok or frame_bgr is None:
                continue
            with torch.no_grad():
                bboxes = detector.detect_faces(frame_bgr, 0.9)
            best = select_largest_face(bboxes)
            if best is None:
                continue
            x_rgb = crop_square_face_rgb(frame_bgr, best, margin=CROP_MARGIN, out_size=CROP_SIZE)
            if x_rgb is None:
                continue

            # Derive variant name from filename stem after _c{crop_idx}_
            stem = Path(str(r.path_d)).stem
            variant = stem.split(f"_c{int(r.crop_idx)}_", 1)[-1]
            if int(r.u) == 1:
                pair = build_pair(
                    x_rgb,
                    video_id=str(r.video_id),
                    crop_idx=int(r.crop_idx),
                    variant=variant,
                    severity=str(r.severity),
                    u=int(r.u),
                    restorer=restorer,
                    use_fp16=use_fp16,
                )
                x_prime_rgb = pair["x_prime_rgb"] if pair["x_prime_rgb"] is not None else x_rgb
            else:
                x_prime_rgb = x_rgb

            d_rgb = load_png_rgb(PROJECT_ROOT / str(r.path_d))
            e_rgb = load_png_rgb(PROJECT_ROOT / str(r.path_e))
            diff_amp = np.clip(np.abs(e_rgb.astype(np.int16) - d_rgb.astype(np.int16)) * 5, 0, 255).astype(np.uint8)
            rows_data.append((grp_name, r, x_rgb, x_prime_rgb, d_rgb, e_rgb, diff_amp))

    if not rows_data:
        LOGGER.warning("No sanity rows could be rendered.")
        return

    tile = 160
    pad = 8
    header_h = 28
    lbl_w = 210
    cols = 5
    w = lbl_w + cols * (tile + pad) + pad
    h = header_h + len(rows_data) * (tile + pad) + pad
    canvas = Image.new("RGB", (w, h), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)

    headers = ["x (crop)", "x' (after U)", "d = D(x')", "e = E(d)", "|e - d| x5"]
    draw.text((pad, 6), "Sample Info", fill=(210, 225, 245))
    for c_idx, hdr in enumerate(headers):
        draw.text((lbl_w + c_idx * (tile + pad), 6), hdr, fill=(210, 225, 245))

    for r_idx, (grp_name, r, x_rgb, xp_rgb, d_rgb, e_rgb, diff_amp) in enumerate(rows_data):
        y0 = header_h + r_idx * (tile + pad)
        info = f"{grp_name}\n{r.video_id} c{r.crop_idx}\nsev={r.severity} u={r.u}\nPSNR={float(r.psnr_d_e):.1f} SSIM={float(r.ssim_d_e):.3f}"
        draw.text((pad, y0 + 20), info, fill=(225, 225, 225))
        for c_idx, arr in enumerate((x_rgb, xp_rgb, d_rgb, e_rgb, diff_amp)):
            im = Image.fromarray(arr, mode="RGB").resize((tile, tile), Image.Resampling.BILINEAR)
            canvas.paste(im, (lbl_w + c_idx * (tile + pad), y0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    LOGGER.info("Saved sanity grid (%d rows) to %s", len(rows_data), out_path)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build v2 degraded/enhanced crop cache.")
    ap.add_argument("--manifest", type=Path, default=None, help="Input manifest_v2.csv")
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw/ff_c23"))
    ap.add_argument("--cache-dir", type=Path, default=None, help="Output cache dir (default: data/v2/cache)")
    ap.add_argument("--train-crops", type=int, default=6)
    ap.add_argument("--eval-crops", type=int, default=6)
    ap.add_argument("--train-variants", type=int, default=1)
    ap.add_argument("--speed-mode", action="store_true", help="Val/test mild u=0 and mild u=1 only.")
    ap.add_argument("--smoke", action="store_true", help="Tiny run on 20 pairs (2 crops/video) into data/v2/smoke.")
    ap.add_argument("--benchmark-only", action="store_true", help="Benchmark 50 crops and print ETA, then exit.")
    ap.add_argument("--bench-crops", type=int, default=50)
    ap.add_argument("--no-fp16", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    manifest_path = args.manifest or (Path("data/v2/smoke/manifest_v2.csv") if args.smoke else Path("data/v2/manifest_v2.csv"))
    cache_dir = args.cache_dir or (Path("data/v2/smoke/cache") if args.smoke else Path("data/v2/cache"))
    runs_dir = Path("runs/v2/smoke") if args.smoke else Path("runs/v2")
    log_dir = runs_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_dir / "build_cache.log", mode="a"), logging.StreamHandler()],
    )

    manifest_df = pd.read_csv(manifest_path, dtype={"source_ids": str, "pair_id": str})
    train_crops = 2 if args.smoke else args.train_crops
    eval_crops = 2 if args.smoke else args.eval_crops
    use_fp16 = not args.no_fp16

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Initializing RetinaFace and GFPGANv1.4 on %s (fp16=%s)...", device, use_fp16)
    detector = init_detection_model("retinaface_resnet50", half=False, device=str(device))
    restorer = create_gfpgan_restorer(GFPGAN_WEIGHTS, device)

    if args.benchmark_only:
        bench = run_benchmark(
            manifest_df=manifest_df,
            raw_dir=args.raw_dir,
            detector=detector,
            restorer=restorer,
            num_bench_crops=args.bench_crops,
            train_crops=train_crops,
            eval_crops=eval_crops,
            train_variants=args.train_variants,
            speed_mode=args.speed_mode,
            use_fp16=use_fp16,
        )
        bench_path = runs_dir / "cache_benchmark.json"
        bench_path.parent.mkdir(parents=True, exist_ok=True)
        bench_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")
        print(json.dumps(bench, indent=2))
        return

    cache_dir.mkdir(parents=True, exist_ok=True)
    attempts_csv = cache_dir / "cache_attempts.csv"
    final_manifest_csv = cache_dir / "cache_manifest.csv"

    done_keys: set[tuple[str, int, str]] = set()
    if attempts_csv.is_file() and attempts_csv.stat().st_size > 0:
        prev = pd.read_csv(attempts_csv)
        for r in prev.itertuples(index=False):
            stem = Path(str(r.path_d)).stem
            variant = stem.split(f"_c{int(r.crop_idx)}_", 1)[-1]
            ok_flag = str(r.enh_ok).lower() in ("true", "1")
            if ok_flag:
                if (PROJECT_ROOT / str(r.path_d)).is_file() and (PROJECT_ROOT / str(r.path_e)).is_file():
                    done_keys.add((str(r.video_id), int(r.crop_idx), variant))
            else:
                done_keys.add((str(r.video_id), int(r.crop_idx), variant))

    LOGGER.info("Manifest videos=%d | Resumed existing sample keys=%d", len(manifest_df), len(done_keys))

    write_hdr = not attempts_csv.is_file() or attempts_csv.stat().st_size == 0
    t_start = time.time()
    new_written = 0

    with attempts_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        if write_hdr:
            writer.writeheader()
            f.flush()

        for v_idx, vrow in enumerate(
            tqdm(manifest_df.itertuples(index=False), total=len(manifest_df), desc="Building v2 cache"),
            start=1,
        ):
            video_id = str(vrow.video_id)
            split = str(vrow.split)
            label = str(vrow.label)
            pair_id = str(vrow.pair_id)
            num_crops = train_crops if split == "train" else eval_crops
            specs = get_variant_specs(split, speed_mode=args.speed_mode, train_variants=args.train_variants)

            # Check if all expected crops & variants for this video might already be done
            expected_variants = []
            for idx_c in range(num_crops):
                if split == "train":
                    for vi in range(args.train_variants):
                        vname, sev, u_val = sample_train_assignment(video_id, idx_c, vi)
                        expected_variants.append((idx_c, vname, sev, u_val, False))
                else:
                    for vname, sev, u_val, comp_e2 in specs:
                        expected_variants.append((idx_c, vname, sev, u_val, comp_e2))

            if all((video_id, idx_c, vname) in done_keys for idx_c, vname, *_ in expected_variants):
                continue

            crops = extract_crops_from_video(args.raw_dir / str(vrow.path), detector, num_crops=num_crops)
            if not crops:
                LOGGER.warning("No face detected in %s (%s)", video_id, vrow.path)
                continue

            crop_map = {c["crop_idx"]: c["x_rgb"] for c in crops}
            video_rows = []
            for idx_c, vname, sev, u_val, comp_e2 in expected_variants:
                if (video_id, idx_c, vname) in done_keys:
                    continue
                x_rgb = crop_map.get(idx_c)
                if x_rgb is None:
                    continue

                res = build_pair(
                    x_rgb=x_rgb,
                    video_id=video_id,
                    crop_idx=idx_c,
                    variant=vname,
                    severity=sev,
                    u=u_val,
                    restorer=restorer,
                    use_fp16=use_fp16,
                    compute_enh2=comp_e2,
                )

                rel_d = (cache_dir / split / label / "d" / f"{video_id}_c{idx_c}_{vname}.png").as_posix()
                rel_e = (cache_dir / split / label / "e" / f"{video_id}_c{idx_c}_{vname}.png").as_posix()
                rel_e2 = ""

                if res["enh_ok"] and res["d_rgb"] is not None and res["e_rgb"] is not None:
                    save_png_rgb(PROJECT_ROOT / rel_d, res["d_rgb"])
                    save_png_rgb(PROJECT_ROOT / rel_e, res["e_rgb"])
                    if comp_e2 and res["enh2_ok"] and res["e2_rgb"] is not None:
                        rel_e2 = (cache_dir / split / label / "e2" / f"{video_id}_c{idx_c}_{vname}.png").as_posix()
                        save_png_rgb(PROJECT_ROOT / rel_e2, res["e2_rgb"])
                else:
                    LOGGER.warning(
                        "Enhancement failed (dropped): video=%s crop=%d var=%s sev=%s u=%d err=%s",
                        video_id, idx_c, vname, sev, u_val, res["error"],
                    )

                video_rows.append(
                    {
                        "path_d": rel_d,
                        "path_e": rel_e,
                        "video_id": video_id,
                        "pair_id": pair_id,
                        "split": split,
                        "label": label,
                        "class3": derive_class3(label, u_val),
                        "crop_idx": idx_c,
                        "severity": sev,
                        "u": u_val,
                        "upstream_enhancer": res["upstream_enhancer"],
                        "enh_ok": bool(res["enh_ok"]),
                        "psnr_d_e": res["psnr_d_e"] if res["psnr_d_e"] is not None else "",
                        "ssim_d_e": res["ssim_d_e"] if res["ssim_d_e"] is not None else "",
                        "degrade_params_json": res["degrade_params_json"],
                        "path_e2": rel_e2,
                        "enh2_ok": bool(res["enh2_ok"]),
                    }
                )
                done_keys.add((video_id, idx_c, vname))

            if video_rows:
                writer.writerows(video_rows)
                f.flush()
                new_written += len(video_rows)

            if v_idx % 50 == 0 or v_idx == len(manifest_df):
                elapsed_min = (time.time() - t_start) / 60.0
                LOGGER.info(
                    "Cache progress: %d/%d videos | %d new rows | %.1f min elapsed",
                    v_idx, len(manifest_df), new_written, elapsed_min,
                )

    elapsed = time.time() - t_start
    LOGGER.info("Cache generation pass finished in %.1fs (%d new rows written)", elapsed, new_written)

    attempts_df = pd.read_csv(attempts_csv)
    fail_report = compute_failure_report(attempts_df)
    fail_path = runs_dir / "cache_failure_report.json"
    fail_path.parent.mkdir(parents=True, exist_ok=True)
    fail_path.write_text(json.dumps(fail_report, indent=2), encoding="utf-8")

    # Drop failed samples from final manifest
    valid_df = attempts_df[attempts_df["enh_ok"].astype(str).str.lower().isin(["true", "1"])].copy()
    valid_df.to_csv(final_manifest_csv, index=False)
    LOGGER.info(
        "Final cache manifest: %s (%d valid rows, %d dropped, max real-vs-fake fail diff = %.4f pp)",
        final_manifest_csv, len(valid_df), fail_report["total_dropped"], fail_report["max_real_fake_diff_pp"],
    )

    if fail_report["stop_triggered"]:
        LOGGER.error("STOPPING: real-vs-fake enhancement failure rate difference exceeded 2pp: %s", fail_report["stop_reasons"])
        raise SystemExit(f"Failure rate difference > 2pp: {fail_report['stop_reasons']}")

    # Signal diagnostic on train
    diag = run_signal_diagnostic(
        valid_df,
        out_json=runs_dir / "cache_signal_diagnostic.json",
        out_fig=runs_dir / "figs" / "signal_diagnostic.png",
    )
    LOGGER.info("Signal diagnostic saved: %s", json.dumps(diag))

    # Sanity visual grid
    render_sanity_pairs(
        valid_df=valid_df,
        manifest_df=manifest_df,
        raw_dir=args.raw_dir,
        detector=detector,
        restorer=restorer,
        out_path=runs_dir / "figs" / "sanity_pairs.png",
        num_crops_train=train_crops,
        use_fp16=use_fp16,
    )


if __name__ == "__main__":
    main()
