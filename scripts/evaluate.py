"""Validation-only evaluation, aggregation/threshold selection, and stream-reliance check.

Never loads or evaluates the test split. Selects crop->video aggregation (mean vs top4_mean)
and threshold rule (eer vs youden) strictly on val, then saves runs/v2/val_metrics.json
and runs/v2/eval_config.json for one-shot test evaluation by eval_final.py.

Usage:
  python -m scripts.evaluate --smoke
  python -m scripts.evaluate
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.eval_metrics import (
    aggregate_crops_to_videos,
    compute_binary_metrics,
    compute_breakdowns,
    compute_config_hash,
    compute_eer,
    derangement_indices,
    find_youden_threshold,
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


def discover_model_families(runs_dir: Path, smoke: bool = False) -> dict[str, list[Path]]:
    """Discover checkpoint families under runs_dir/checkpoints."""
    ckpt_root = runs_dir / "checkpoints"
    if smoke:
        families = {
            "Model_A": [ckpt_root / "smoke_A_seed0" / "best.pt"],
            "Model_B": [ckpt_root / "smoke_B_seed0" / "best.pt"],
            "Model_C_resid": [ckpt_root / "smoke_C_resid_seed0" / "best.pt"],
        }
        return {k: v for k, v in families.items() if all(p.is_file() for p in v)}

    train_sum = runs_dir / "training_summary.json"
    chosen_c = "resid"
    if train_sum.is_file():
        chosen_c = json.loads(train_sum.read_text(encoding="utf-8")).get("chosen_c_fusion", "resid")

    candidates = {
        "Model_A": [ckpt_root / f"Model_A_seed{s}" / "best.pt" for s in (0, 1, 2)],
        "Model_A_b2": [ckpt_root / f"Model_A_b2_seed{s}" / "best.pt" for s in (0, 1, 2)],
        "Model_B": [ckpt_root / f"Model_B_seed{s}" / "best.pt" for s in (0, 1, 2)],
        f"Model_C_{chosen_c}": [ckpt_root / f"Model_C_{chosen_c}_seed{s}" / "best.pt" for s in (0, 1, 2)],
    }
    return {k: [p for p in ps if p.is_file()] for k, ps in candidates.items() if any(p.is_file() for p in ps)}


def evaluate_val_predictions(
    val_df: pd.DataFrame,
    raw_preds: dict[str, list[tuple[np.ndarray, np.ndarray, dict]]],
    agg_rule: str,
    thresh_rule: str,
    boot_pairs: list[np.ndarray],
) -> tuple[dict[str, Any], dict[str, float], dict[str, pd.DataFrame]]:
    """Compute per-seed and ensemble metrics on val for given (agg_rule, thresh_rule)."""
    models_out: dict[str, Any] = {}
    chosen_thresholds: dict[str, float] = {}
    ens_vid_dfs: dict[str, pd.DataFrame] = {}

    for fam, seed_items in raw_preds.items():
        seed_vid_dfs = []
        seed_logits_list = []
        seed_l3_list = []
        per_seed_records = []

        for logits, l3, cfg in seed_items:
            seed_logits_list.append(logits)
            seed_l3_list.append(l3)
            vdf = aggregate_crops_to_videos(val_df, logits, l3, agg=agg_rule)
            seed_vid_dfs.append(vdf)

            y = vdf["y"].to_numpy()
            p = vdf["prob"].to_numpy()
            if thresh_rule == "eer":
                _, tau = compute_eer(y, p)
            elif thresh_rule == "youden":
                tau = find_youden_threshold(y, p)
            else:
                raise ValueError(f"Unknown thresh_rule: {thresh_rule}")

            bm = compute_binary_metrics(y, p, threshold=tau)
            bd = compute_breakdowns(vdf, threshold=tau)
            per_seed_records.append(
                {
                    "seed": int(cfg["seed"]),
                    "threshold": round(float(tau), 6),
                    "binary": bm,
                    "breakdowns": bd,
                }
            )

        # Seed-averaged score at crop level -> aggregate to video
        ens_logits = np.mean(seed_logits_list, axis=0)
        ens_l3 = np.mean(seed_l3_list, axis=0)
        ens_vdf = aggregate_crops_to_videos(val_df, ens_logits, ens_l3, agg=agg_rule)
        ens_vid_dfs[fam] = ens_vdf

        ey = ens_vdf["y"].to_numpy()
        ep = ens_vdf["prob"].to_numpy()
        if thresh_rule == "eer":
            _, ens_tau = compute_eer(ey, ep)
        else:
            ens_tau = find_youden_threshold(ey, ep)
        chosen_thresholds[fam] = round(float(ens_tau), 6)

        ens_bm = compute_binary_metrics(ey, ep, threshold=ens_tau)
        ens_bd = compute_breakdowns(ens_vdf, threshold=ens_tau)
        ens_ci = pair_bootstrap_ci(ens_vdf, threshold=ens_tau, boot_pairs=boot_pairs)

        seed_summary = {
            m: mean_sd([r["binary"][m] for r in per_seed_records])
            for m in ("auc", "ap", "eer", "acc", "fpr_at_tpr95", "tpr_at_fpr1pct")
        }
        seed_bd_summary = {
            m: mean_sd([r["breakdowns"][m] for r in per_seed_records])
            for m in ("real_u0_fpr", "real_u1_fpr", "enhancement_gap", "fake_u0_recall", "fake_u1_recall", "cls3_acc")
        }

        models_out[fam] = {
            "n_seeds": len(seed_items),
            "per_seed": per_seed_records,
            "per_seed_mean_sd": {**seed_summary, **seed_bd_summary},
            "ensemble": {
                "threshold": round(float(ens_tau), 6),
                "binary": ens_bm,
                "breakdowns": ens_bd,
                "bootstrap_ci95": ens_ci,
            },
        }

    return models_out, chosen_thresholds, ens_vid_dfs


def run_stream_reliance(
    val_df: pd.DataFrame,
    ckpt_paths: list[Path],
    threshold: float,
    agg_rule: str,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run C stream-reliance test across (normal, shuffle_e, shuffle_d, d_d)."""
    modes = ("normal", "shuffle_e", "shuffle_d", "d_d")
    per_mode_seed_aucs: dict[str, list[float]] = {m: [] for m in modes}
    per_mode_logits: dict[str, list[np.ndarray]] = {m: [] for m in modes}
    per_mode_l3: dict[str, list[np.ndarray]] = {m: [] for m in modes}

    for ckpt_path in ckpt_paths:
        model, cfg = load_v2_checkpoint(ckpt_path, device)
        seed = int(cfg["seed"])
        inc_res = bool(cfg.get("include_residual", False))
        perm_e = derangement_indices(len(val_df), seed=1000 + seed)
        perm_d = derangement_indices(len(val_df), seed=2000 + seed)

        for mode in modes:
            perm = perm_e if mode == "shuffle_e" else (perm_d if mode == "shuffle_d" else None)
            logits, l3 = predict_dataset(model, val_df, device, include_residual=inc_res, batch_size=batch_size, mode=mode, perm=perm)
            per_mode_logits[mode].append(logits)
            per_mode_l3[mode].append(l3)
            vdf = aggregate_crops_to_videos(val_df, logits, l3, agg=agg_rule)
            bm = compute_binary_metrics(vdf["y"].to_numpy(), vdf["prob"].to_numpy(), threshold=threshold)
            per_mode_seed_aucs[mode].append(bm["auc"])

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out: dict[str, Any] = {}
    base_auc = None
    for mode in modes:
        ens_vdf = aggregate_crops_to_videos(
            val_df,
            np.mean(per_mode_logits[mode], axis=0),
            np.mean(per_mode_l3[mode], axis=0),
            agg=agg_rule,
        )
        bm = compute_binary_metrics(ens_vdf["y"].to_numpy(), ens_vdf["prob"].to_numpy(), threshold=threshold)
        bd = compute_breakdowns(ens_vdf, threshold=threshold)
        if mode == "normal":
            base_auc = bm["auc"]
        out[mode] = {
            "per_seed_auc": mean_sd(per_mode_seed_aucs[mode]),
            "ensemble_binary": bm,
            "ensemble_breakdowns": bd,
            "auc_drop_vs_normal": round(float((base_auc or bm["auc"]) - bm["auc"]), 4),
        }

    out["warning_e_unused"] = bool(out["shuffle_e"]["auc_drop_vs_normal"] < 0.01)
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate v2 checkpoints on validation split only.")
    ap.add_argument("--cache-manifest", type=Path, default=None)
    ap.add_argument("--runs-dir", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    cache_manifest = args.cache_manifest or (
        Path("data/v2/smoke/cache/cache_manifest.csv") if args.smoke else Path("data/v2/cache/cache_manifest.csv")
    )
    runs_dir = args.runs_dir or (Path("runs/v2/smoke") if args.smoke else Path("runs/v2"))
    n_boot = 200 if args.smoke else args.n_boot

    log_dir = runs_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_dir / "evaluate_val.log", mode="w"), logging.StreamHandler()],
    )

    df = pd.read_csv(cache_manifest)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    families = discover_model_families(runs_dir, smoke=args.smoke)
    if not families:
        raise SystemExit(f"No checkpoints found under {runs_dir / 'checkpoints'}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Evaluating %d model families on val (%d rows, %d unique pairs)...",
                len(families), len(val_df), val_df["pair_id"].nunique())

    raw_preds: dict[str, list[tuple[np.ndarray, np.ndarray, dict]]] = {}
    for fam, ckpts in families.items():
        raw_preds[fam] = []
        for ckpt_p in ckpts:
            model, cfg = load_v2_checkpoint(ckpt_p, device)
            inc_res = bool(cfg.get("include_residual", False))
            logits, l3 = predict_dataset(model, val_df, device, include_residual=inc_res, batch_size=args.batch_size)
            raw_preds[fam].append((logits, l3, cfg))
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    boot_pairs = sample_bootstrap_pairs(val_df["pair_id"].to_numpy(), n_boot=n_boot, seed=42)

    # 1. Compare aggregation rules (mean vs top4_mean) on val using EER threshold
    agg_comparison = {}
    for agg in ("mean", "top4_mean"):
        mods, _, _ = evaluate_val_predictions(val_df, raw_preds, agg_rule=agg, thresh_rule="eer", boot_pairs=boot_pairs)
        aucs = {k: v["ensemble"]["binary"]["auc"] for k, v in mods.items()}
        agg_comparison[agg] = {"per_model_ensemble_auc": aucs, "mean_auc": round(float(np.mean(list(aucs.values()))), 6)}

    chosen_agg = max(("mean", "top4_mean"), key=lambda a: (round(agg_comparison[a]["mean_auc"], 6), 1 if a == "mean" else 0))

    # 2. Compare threshold rules (eer vs youden) on val under chosen_agg
    thresh_comparison = {}
    for tr in ("eer", "youden"):
        mods, _, _ = evaluate_val_predictions(val_df, raw_preds, agg_rule=chosen_agg, thresh_rule=tr, boot_pairs=boot_pairs)
        thresh_comparison[tr] = {
            k: {
                "threshold": v["ensemble"]["threshold"],
                "acc": v["ensemble"]["binary"]["acc"],
                "enhancement_gap": v["ensemble"]["breakdowns"]["enhancement_gap"],
            }
            for k, v in mods.items()
        }

    # Prefer EER by default unless Youden improves mean accuracy by > 0.005 without worsening gap
    eer_acc = float(np.mean([v["acc"] for v in thresh_comparison["eer"].values()]))
    you_acc = float(np.mean([v["acc"] for v in thresh_comparison["youden"].values()]))
    eer_gap = float(np.mean([abs(v["enhancement_gap"]) for v in thresh_comparison["eer"].values()]))
    you_gap = float(np.mean([abs(v["enhancement_gap"]) for v in thresh_comparison["youden"].values()]))
    chosen_thresh_rule = "youden" if (you_acc > eer_acc + 0.005 and you_gap <= eer_gap + 0.005) else "eer"

    models_out, chosen_thresholds, ens_vid_dfs = evaluate_val_predictions(
        val_df, raw_preds, agg_rule=chosen_agg, thresh_rule=chosen_thresh_rule, boot_pairs=boot_pairs
    )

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
            val_df,
            families[c_fam],
            threshold=chosen_thresholds[c_fam],
            agg_rule=chosen_agg,
            device=device,
            batch_size=args.batch_size,
        )

    eval_cfg = {
        "cache_manifest": cache_manifest.as_posix(),
        "chosen_agg": chosen_agg,
        "chosen_thresh_rule": chosen_thresh_rule,
        "thresholds": chosen_thresholds,
        "families": {k: [p.as_posix() for p in v] for k, v in families.items()},
        "n_boot": n_boot,
    }
    eval_cfg["config_hash"] = compute_config_hash(eval_cfg)

    val_report = {
        "split": "val",
        "n_crops": int(len(val_df)),
        "n_pairs": int(val_df["pair_id"].nunique()),
        "chosen_agg": chosen_agg,
        "chosen_thresh_rule": chosen_thresh_rule,
        "agg_comparison": agg_comparison,
        "thresh_comparison": thresh_comparison,
        "models": models_out,
        "paired_auc_differences": paired_diffs,
        "stream_reliance_c": reliance,
    }

    (runs_dir / "val_metrics.json").write_text(json.dumps(val_report, indent=2), encoding="utf-8")
    (runs_dir / "eval_config.json").write_text(json.dumps(eval_cfg, indent=2), encoding="utf-8")
    LOGGER.info("Saved %s and %s (agg=%s, thresh_rule=%s)", runs_dir / "val_metrics.json", runs_dir / "eval_config.json", chosen_agg, chosen_thresh_rule)

    print("\n=== VAL SUMMARY ===")
    print(f"Chosen agg={chosen_agg}, thresh_rule={chosen_thresh_rule}")
    for fam, m in models_out.items():
        eb = m["ensemble"]["binary"]
        ed = m["ensemble"]["breakdowns"]
        ci = m["ensemble"]["bootstrap_ci95"]["auc_ci95"]
        print(
            f"{fam:<15} AUC={eb['auc']:.4f} {ci} AP={eb['ap']:.4f} EER={eb['eer']:.4f} "
            f"Acc={eb['acc']:.4f} FPR_u0={ed['real_u0_fpr']:.4f} FPR_u1={ed['real_u1_fpr']:.4f} "
            f"Gap={ed['enhancement_gap']:+.4f} cls3={ed['cls3_acc']:.4f}"
        )


if __name__ == "__main__":
    main()
