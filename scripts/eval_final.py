"""One-shot held-out test evaluation for v2 models, guarded by an external lock file.

Reads validation-selected aggregation rule, threshold rule, and fixed thresholds from
runs/v2/eval_config.json. Refuses to run a second time unless --force and --force-reason
are explicitly provided. Writes runs/v2/final/test_metrics.json and runs/v2/test_eval.lock.

Usage:
  python -m scripts.eval_final --smoke
  python -m scripts.eval_final
  python -m scripts.eval_final --force --force-reason "Re-evaluating after..."
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from scripts.evaluate import run_stream_reliance
from src.eval_metrics import (
    aggregate_crops_to_videos,
    compute_binary_metrics,
    compute_breakdowns,
    compute_config_hash,
    load_v2_checkpoint,
    mean_sd,
    pair_bootstrap_ci,
    paired_auc_diff_bootstrap,
    predict_dataset,
    sample_bootstrap_pairs,
    sigmoid_np,
)


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def check_cross_dataset_availability(raw_ffpp_dir: Path = Path("data/raw/ff_c23")) -> dict[str, Any]:
    """Check for Celeb-DF v2 and other FF++ manipulations; skip cleanly if absent."""
    celeb_candidates = [Path("data/raw/Celeb-DF-v2"), Path("Celeb-DF-v2"), Path(".")]
    celeb_list = None
    for cdir in celeb_candidates:
        cand = cdir / "List_of_testing_videos.txt"
        if cand.is_file():
            celeb_list = cand
            break

    other_ffpp = {}
    for manip in ("Face2Face", "FaceSwap", "NeuralTextures"):
        mdir = raw_ffpp_dir / manip
        n_files = len(list(mdir.glob("*.mp4"))) if mdir.is_dir() else 0
        other_ffpp[manip] = {"present": n_files > 0, "num_videos": n_files}

    return {
        "celeb_df_v2": {
            "status": "found" if celeb_list is not None else "skipped",
            "reason": (
                f"Found {celeb_list}"
                if celeb_list is not None
                else "List_of_testing_videos.txt not found. To run cross-dataset eval, place Celeb-DF v2 "
                     "under data/raw/Celeb-DF-v2/ containing Celeb-real/, Celeb-synthesis/, YouTube-real/, "
                     "and List_of_testing_videos.txt."
            ),
        },
        "other_ffpp_manipulations": other_ffpp,
        "cross_enhancer": {"status": "skipped", "reason": "Skipped per Speed Mode configuration (CodeFormer not installed)."},
    }


def check_and_acquire_lock(
    lock_path: Path,
    audit_log_path: Path,
    config_hash: str,
    force: bool,
    force_reason: str | None,
) -> dict[str, Any]:
    """Enforce single-run test lock; require explicit --force and --force-reason to re-run."""
    if lock_path.exists():
        prev = json.loads(lock_path.read_text(encoding="utf-8"))
        if not force:
            raise SystemExit(
                f"REFUSING second test evaluation: lock file exists at {lock_path} "
                f"(ran at {prev.get('timestamp')}, config_hash={prev.get('config_hash')}). "
                f"Pass --force --force-reason \"<reason>\" only if explicitly authorized."
            )
        if not force_reason or not force_reason.strip():
            raise SystemExit("REFUSING forced test evaluation without a non-empty --force-reason.")

    ts = datetime.now(timezone.utc).isoformat()
    lock_payload = {
        "timestamp": ts,
        "config_hash": config_hash,
        "forced": bool(force),
        "force_reason": force_reason.strip() if force_reason else None,
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")
    with audit_log_path.open("a", encoding="utf-8") as af:
        af.write(json.dumps(lock_payload) + "\n")
    return lock_payload


def run_final_test_eval(
    eval_config_path: Path,
    lock_path: Path,
    final_dir: Path,
    audit_log_path: Path,
    batch_size: int = 32,
    n_boot: int | None = None,
    force: bool = False,
    force_reason: str | None = None,
) -> dict[str, Any]:
    """Run one-shot test evaluation from eval_config.json."""
    eval_cfg = json.loads(eval_config_path.read_text(encoding="utf-8"))
    cfg_hash = eval_cfg.get("config_hash") or compute_config_hash(eval_cfg)

    lock_payload = check_and_acquire_lock(
        lock_path=lock_path,
        audit_log_path=audit_log_path,
        config_hash=cfg_hash,
        force=force,
        force_reason=force_reason,
    )

    cache_manifest = Path(eval_cfg["cache_manifest"])
    chosen_agg = eval_cfg["chosen_agg"]
    chosen_thresh_rule = eval_cfg["chosen_thresh_rule"]
    thresholds: dict[str, float] = {k: float(v) for k, v in eval_cfg["thresholds"].items()}
    families: dict[str, list[Path]] = {k: [Path(p) for p in ps] for k, ps in eval_cfg["families"].items()}
    boot_n = n_boot if n_boot is not None else int(eval_cfg.get("n_boot", 2000))

    df = pd.read_csv(cache_manifest)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    boot_pairs = sample_bootstrap_pairs(test_df["pair_id"].to_numpy(), n_boot=boot_n, seed=42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Running final test eval (%d crops, %d pairs, agg=%s, thresh_rule=%s)",
                len(test_df), test_df["pair_id"].nunique(), chosen_agg, chosen_thresh_rule)

    models_out: dict[str, Any] = {}
    ens_vid_dfs: dict[str, pd.DataFrame] = {}
    crop_pred_df = test_df[["path_d", "path_e", "video_id", "pair_id", "label", "class3", "crop_idx", "severity", "u"]].copy()
    crop_pred_df["y"] = (crop_pred_df["label"].astype(str) == "FAKE").astype(int)

    for fam, ckpts in families.items():
        tau = thresholds[fam]
        seed_logits_list = []
        seed_l3_list = []
        per_seed_records = []

        for ckpt_p in ckpts:
            model, cfg = load_v2_checkpoint(ckpt_p, device)
            inc_res = bool(cfg.get("include_residual", False))
            logits, l3 = predict_dataset(model, test_df, device, include_residual=inc_res, batch_size=batch_size)
            seed_logits_list.append(logits)
            seed_l3_list.append(l3)

            vdf = aggregate_crops_to_videos(test_df, logits, l3, agg=chosen_agg)
            bm = compute_binary_metrics(vdf["y"].to_numpy(), vdf["prob"].to_numpy(), threshold=tau)
            bd = compute_breakdowns(vdf, threshold=tau)
            per_seed_records.append(
                {
                    "seed": int(cfg["seed"]),
                    "checkpoint": ckpt_p.as_posix(),
                    "threshold": tau,
                    "binary": bm,
                    "breakdowns": bd,
                }
            )
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        ens_logits = np.mean(seed_logits_list, axis=0)
        ens_l3 = np.mean(seed_l3_list, axis=0)
        ens_probs = sigmoid_np(ens_logits)
        crop_pred_df[f"{fam}_prob"] = np.round(ens_probs, 6)
        crop_pred_df[f"{fam}_pred"] = (ens_probs >= tau).astype(int)

        ens_vdf = aggregate_crops_to_videos(test_df, ens_logits, ens_l3, agg=chosen_agg)
        ens_vid_dfs[fam] = ens_vdf

        ens_bm = compute_binary_metrics(ens_vdf["y"].to_numpy(), ens_vdf["prob"].to_numpy(), threshold=tau)
        ens_bd = compute_breakdowns(ens_vdf, threshold=tau)
        ens_ci = pair_bootstrap_ci(ens_vdf, threshold=tau, boot_pairs=boot_pairs)

        seed_summary = {
            m: mean_sd([r["binary"][m] for r in per_seed_records])
            for m in ("auc", "ap", "eer", "acc", "fpr_at_tpr95", "tpr_at_fpr1pct")
        }
        seed_bd_summary = {
            m: mean_sd([r["breakdowns"][m] for r in per_seed_records])
            for m in ("real_u0_fpr", "real_u1_fpr", "enhancement_gap", "fake_u0_recall", "fake_u1_recall", "cls3_acc")
        }

        models_out[fam] = {
            "n_seeds": len(ckpts),
            "threshold": tau,
            "per_seed": per_seed_records,
            "per_seed_mean_sd": {**seed_summary, **seed_bd_summary},
            "ensemble": {
                "binary": ens_bm,
                "breakdowns": ens_bd,
                "bootstrap_ci95": ens_ci,
            },
        }

    c_fam = next((k for k in families if k.startswith("Model_C")), None)
    paired_diffs = {}
    if c_fam is not None:
        for other in families:
            if other != c_fam:
                paired_diffs[f"{c_fam} - {other}"] = paired_auc_diff_bootstrap(
                    ens_vid_dfs[c_fam], ens_vid_dfs[other], boot_pairs
                )

    reliance = {}
    if c_fam is not None:
        reliance = run_stream_reliance(
            test_df,
            families[c_fam],
            threshold=thresholds[c_fam],
            agg_rule=chosen_agg,
            device=device,
            batch_size=batch_size,
        )

    cross_ds = check_cross_dataset_availability()

    final_dir.mkdir(parents=True, exist_ok=True)
    crop_pred_df.to_csv(final_dir / "test_crop_predictions.csv", index=False)
    if c_fam is not None:
        vid_out = ens_vid_dfs[c_fam].copy()
        for fam, vdf in ens_vid_dfs.items():
            vid_out[f"{fam}_prob"] = np.round(vdf["prob"].to_numpy(), 6)
            vid_out[f"{fam}_pred"] = (vdf["prob"].to_numpy() >= thresholds[fam]).astype(int)
        vid_out.to_csv(final_dir / "test_video_predictions.csv", index=False)

    report = {
        "split": "test",
        "lock": lock_payload,
        "config_hash": cfg_hash,
        "n_crops": int(len(test_df)),
        "n_pairs": int(test_df["pair_id"].nunique()),
        "n_boot": boot_n,
        "chosen_agg": chosen_agg,
        "chosen_thresh_rule": chosen_thresh_rule,
        "thresholds": thresholds,
        "models": models_out,
        "paired_auc_differences": paired_diffs,
        "stream_reliance_c": reliance,
        "cross_dataset_and_enhancer": cross_ds,
    }
    out_json = final_dir / "test_metrics.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="One-shot held-out test evaluation.")
    ap.add_argument("--eval-config", type=Path, default=None)
    ap.add_argument("--lock-file", type=Path, default=None)
    ap.add_argument("--final-dir", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="Authorize re-running test evaluation.")
    ap.add_argument("--force-reason", type=str, default=None, help="Explicit reason required with --force.")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    runs_dir = Path("runs/v2/smoke") if args.smoke else Path("runs/v2")
    eval_cfg_p = args.eval_config or (runs_dir / "eval_config.json")
    lock_p = args.lock_file or (runs_dir / "test_eval.lock")
    final_dir = args.final_dir or (runs_dir / "final")
    audit_log = runs_dir / "test_eval_audit.log"

    log_dir = runs_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_dir / "eval_final.log", mode="a"), logging.StreamHandler()],
    )

    report = run_final_test_eval(
        eval_config_path=eval_cfg_p,
        lock_path=lock_p,
        final_dir=final_dir,
        audit_log_path=audit_log,
        batch_size=args.batch_size,
        n_boot=args.n_boot,
        force=args.force,
        force_reason=args.force_reason,
    )

    print("\n=== FINAL HELD-OUT TEST SUMMARY ===")
    for fam, m in report["models"].items():
        ms = m["per_seed_mean_sd"]
        eb = m["ensemble"]["binary"]
        ed = m["ensemble"]["breakdowns"]
        ci = m["ensemble"]["bootstrap_ci95"]["auc_ci95"]
        print(
            f"{fam:<15} SeedAUC={ms['auc']['mean']:.4f}±{ms['auc']['sd']:.4f} | "
            f"EnsAUC={eb['auc']:.4f} {ci} AP={eb['ap']:.4f} EER={eb['eer']:.4f} "
            f"Acc={eb['acc']:.4f} FPR@95={eb['fpr_at_tpr95']:.4f} TPR@1%={eb['tpr_at_fpr1pct']:.4f} | "
            f"FPR_u0={ed['real_u0_fpr']:.4f} FPR_u1={ed['real_u1_fpr']:.4f} Gap={ed['enhancement_gap']:+.4f} "
            f"cls3={ed['cls3_acc']:.4f}"
        )
    print("\n=== PAIRED AUC DIFFERENCES (2000x pair bootstrap) ===")
    for k, v in report["paired_auc_differences"].items():
        print(f"  {k:<25} diff={v['diff']:+.4f} CI95={v['ci95']} includes_zero={v['includes_zero']}")
    print("\n=== STREAM RELIANCE (C) ===")
    for k, v in report["stream_reliance_c"].items():
        if isinstance(v, dict) and "ensemble_binary" in v:
            print(f"  {k:<12} EnsAUC={v['ensemble_binary']['auc']:.4f} (drop={v['auc_drop_vs_normal']:+.4f}) Gap={v['ensemble_breakdowns']['enhancement_gap']:+.4f}")


if __name__ == "__main__":
    main()
