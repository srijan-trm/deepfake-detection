"""Step 7: Final held-out test evaluation from saved checkpoints (requires --final).

Evaluates baseline_A, baseline_C, and v3_C (3 seeds each) on the test split using
their saved checkpoints and validation-calibrated thresholds from each JSON sidecar.
Never retunes thresholds or modifies model selection.

Saves results to results/test_metrics.json and logs the run to results/test_runs.log.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from src.image_pipeline.ablation_and_gradcam import derangement_indices, eval_c_from_features, extract_c_stream_features
from src.image_pipeline.eval_baseline_ci import CLASSES, N_BOOT, compute_metrics
from src.image_pipeline.finetune import PairDataset
from src.image_pipeline.robustness import BATCH_SIZE, mean_sd
from src.train.train_and_eval_video import (
    FAKE_IDX,
    aggregate_video_probs,
    build_model,
    fake_subset_recall,
    predict_probs,
)


DESIGNS = {
    "baseline_A": [
        Path(f"results/checkpoints/baseline/Model_A_X_seed{s}.pt") for s in (0, 1, 2)
    ],
    "baseline_C": [
        Path(f"results/checkpoints/baseline/Model_C_both_seed{s}.pt") for s in (0, 1, 2)
    ],
    "v3_C": [
        Path(f"results/checkpoints/v3/Model_C_both_seed{s}.pt") for s in (0, 1, 2)
    ],
}


@torch.no_grad()
def eval_v3_from_features(
    model: torch.nn.Module,
    fx: torch.Tensor,
    fe: torch.Tensor,
    y_true: np.ndarray,
    tau: float,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, float]:
    """Evaluate ModelC_V3 head from precomputed (fx, fe) stream features."""
    model.eval()
    probs_list = []
    for start in range(0, len(fx), batch_size):
        bx = fx[start : start + batch_size].to(device)
        be = fe[start : start + batch_size].to(device)
        fused = torch.cat([bx, be, torch.abs(bx - be)], dim=1)
        logits = model.head(fused)
        probs_list.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    preds = np.array([CLASSES[i] for i in probs.argmax(axis=1)])
    fake_prob = probs[:, FAKE_IDX]
    y_bin = (y_true == "FAKE").astype(int)
    return {
        "fpr_real": float((preds[y_true == "REAL"] == "FAKE").mean()),
        "fpr_enhanced_real": float((preds[y_true == "ENHANCED-REAL"] == "FAKE").mean()),
        "roc_auc_binary": float(roc_auc_score(y_bin, fake_prob)),
        "cal_fake_recall": float((fake_prob[y_true == "FAKE"] >= tau).mean()),
    }


def ci95(arr: list[float]) -> list[float]:
    return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]


def compute_level_metrics(
    sub_df: pd.DataFrame,
    probs: np.ndarray,
    tau: float,
    is_video: bool = False,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute point metrics for one level (crop or video) using fixed sidecar tau."""
    if not is_video:
        y = sub_df["label"].to_numpy()
        preds = np.array([CLASSES[i] for i in probs.argmax(axis=1)])
        p_fake = probs[:, FAKE_IDX]
        vids = sub_df["video"].to_numpy()
        ver_rec = fake_subset_recall(sub_df, preds)
    else:
        y, preds, v_probs, vids = aggregate_video_probs(sub_df, probs)
        p_fake = v_probs[:, FAKE_IDX]
        ver_rec = {}
        for ver in ("deg", "enh"):
            m = ((sub_df["label"] != "FAKE") | (sub_df["x_version"] == ver)).to_numpy()
            vy, vp, _, _ = aggregate_video_probs(sub_df[m].reset_index(drop=True), probs[m])
            ver_rec[f"fake_{ver}_recall"] = float((vp[vy == "FAKE"] == "FAKE").mean())

    m_base = compute_metrics(y, preds, p_fake)
    gap_def = float(m_base["fpr_enhanced_real"] - m_base["fpr_real"])

    cal_pred = p_fake >= tau
    cal_rec = float(cal_pred[y == "FAKE"].mean())
    cal_fpr_r = float(cal_pred[y == "REAL"].mean())
    cal_fpr_er = float(cal_pred[y == "ENHANCED-REAL"].mean())
    gap_cal = cal_fpr_er - cal_fpr_r

    metrics = {
        "acc_binary": round(float(m_base["acc_binary"]), 4),
        "roc_auc_binary": round(float(m_base["roc_auc_binary"]), 4),
        "fpr_real": round(float(m_base["fpr_real"]), 4),
        "fpr_enhanced_real": round(float(m_base["fpr_enhanced_real"]), 4),
        "fpr_gap_default": round(gap_def, 4),
        "fake_deg_recall": round(float(ver_rec["fake_deg_recall"]), 4),
        "fake_enh_recall": round(float(ver_rec["fake_enh_recall"]), 4),
        "tau": round(float(tau), 4),
        "cal_fake_recall": round(cal_rec, 4),
        "cal_fpr_real": round(cal_fpr_r, 4),
        "cal_fpr_enhanced_real": round(cal_fpr_er, 4),
        "fpr_gap_cal": round(gap_cal, 4),
    }
    return metrics, vids, y, preds, p_fake


def bootstrap_level_cis(
    vids: np.ndarray,
    y: np.ndarray,
    preds: np.ndarray,
    p_fake: np.ndarray,
    tau: float,
    boot_vids: list[np.ndarray],
    x_version: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """Compute 95% cluster bootstrap CIs using pre-sampled video ID lists."""
    vid_to_idx = {v: np.where(vids == v)[0] for v in np.unique(vids)}
    buckets: dict[str, list[float]] = {
        "acc_binary": [],
        "roc_auc_binary": [],
        "fpr_real": [],
        "fpr_enhanced_real": [],
        "fpr_gap_default": [],
        "cal_fake_recall": [],
        "cal_fpr_real": [],
        "cal_fpr_enhanced_real": [],
        "fpr_gap_cal": [],
    }
    if x_version is not None:
        buckets["fake_deg_recall"] = []
        buckets["fake_enh_recall"] = []

    for sv in boot_vids:
        idx = np.concatenate([vid_to_idx[v] for v in sv])
        yt = y[idx]
        pr = preds[idx]
        fp = p_fake[idx]
        yb = (yt == "FAKE").astype(int)
        pb = (pr == "FAKE").astype(int)

        buckets["acc_binary"].append(float(accuracy_score(yb, pb)))
        if len(np.unique(yb)) == 2:
            buckets["roc_auc_binary"].append(float(roc_auc_score(yb, fp)))

        fr = float((pr[yt == "REAL"] == "FAKE").mean())
        fer = float((pr[yt == "ENHANCED-REAL"] == "FAKE").mean())
        buckets["fpr_real"].append(fr)
        buckets["fpr_enhanced_real"].append(fer)
        buckets["fpr_gap_default"].append(fer - fr)

        cp = fp >= tau
        cfr = float(cp[yt == "REAL"].mean())
        cfer = float(cp[yt == "ENHANCED-REAL"].mean())
        buckets["cal_fake_recall"].append(float(cp[yt == "FAKE"].mean()))
        buckets["cal_fpr_real"].append(cfr)
        buckets["cal_fpr_enhanced_real"].append(cfer)
        buckets["fpr_gap_cal"].append(cfer - cfr)

        if x_version is not None:
            xv = x_version[idx]
            dm = (yt == "FAKE") & (xv == "deg")
            ehm = (yt == "FAKE") & (xv == "enh")
            if dm.any():
                buckets["fake_deg_recall"].append(float((pr[dm] == "FAKE").mean()))
            if ehm.any():
                buckets["fake_enh_recall"].append(float((pr[ehm] == "FAKE").mean()))

    return {k: ci95(v) for k, v in buckets.items() if v}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Final held-out test evaluation from saved checkpoints.")
    ap.add_argument("--final", action="store_true", help="Required flag to authorize test split evaluation.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.final:
        raise SystemExit("Refusing to evaluate on test split without --final.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv("data/enhanced/dataset.csv")
    man = pd.read_csv("manifest.csv").set_index("path")["split"].to_dict()
    assert (df["video"].map(man) == df["split"]).all(), "dataset.csv splits do not match manifest.csv"

    test_df = df[df["split"] == "test"].reset_index(drop=True)
    keep_mask = (~test_df["low_id"]).to_numpy()
    subsets = {"all": np.ones(len(test_df), dtype=bool), "excl_low_id": keep_mask}

    counts_info = {}
    for sub_name, mask in subsets.items():
        sdf = test_df[mask]
        counts_info[sub_name] = {
            "total_crops": int(len(sdf)),
            "unique_videos": int(sdf["video"].nunique()),
            "by_label_crops": {lbl: int((sdf["label"] == lbl).sum()) for lbl in CLASSES},
            "by_label_videos": {lbl: int(sdf[sdf["label"] == lbl]["video"].nunique()) for lbl in CLASSES},
        }
    print("=== TEST SPLIT COUNTS ===")
    for sub_name, c in counts_info.items():
        print(f"  {sub_name}: {c['total_crops']} crops across {c['unique_videos']} unique videos | by_label_videos={c['by_label_videos']}")

    # Pre-sample paired bootstrap video IDs per subset (1000 resamples, seed=42)
    boot_vids_by_sub: dict[str, list[np.ndarray]] = {}
    for sub_name, mask in subsets.items():
        rng = np.random.default_rng(42)
        uvids = np.unique(test_df.loc[mask, "video"].to_numpy())
        boot_vids_by_sub[sub_name] = [rng.choice(uvids, size=len(uvids), replace=True) for _ in range(N_BOOT)]

    results: dict = {
        "date": datetime.now(timezone.utc).isoformat(),
        "test_counts": counts_info,
        "designs": {},
        "paired_auc_differences": {},
        "ablations": {},
    }

    ens_p_fake_store: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]] = {
        sub: {"crop": {}, "video": {}} for sub in subsets
    }

    ablation_cases = ["full", "blank_X_zero", "blank_enhX_zero", "swap_X_rand", "swap_enhX_rand"]

    for design_name, ckpt_paths in DESIGNS.items():
        seed_probs_list = []
        seed_crop_taus = []
        seed_vid_taus = []
        per_seed_records = []
        ab_runs: dict[str, dict[str, list[dict[str, float]]]] = {
            sub: {c: [] for c in ablation_cases} for sub in subsets
        }

        for ckpt_path in ckpt_paths:
            sidecar_path = ckpt_path.with_suffix(".json")
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            seed = int(cfg["seed"])

            norm = ckpt["normalisation"]
            transform = timm.data.create_transform(
                input_size=tuple(ckpt["input_size"]),
                mean=tuple(norm["mean"]),
                std=tuple(norm["std"]),
                interpolation=norm["interpolation"],
                crop_pct=norm["crop_pct"],
                is_training=False,
            )
            loader = DataLoader(
                PairDataset(test_df, transform),
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=4,
                pin_memory=True,
            )

            model, is_binary = build_model(cfg["train_variant"], cfg["arch_variant"])
            model.load_state_dict({k: v.to(device) for k, v in ckpt["model_state_dict"].items()})
            model = model.to(device)

            probs = predict_probs(model, loader, device, is_binary=is_binary)
            crop_tau = float(sidecar["calibrated_thresholds"]["crop_tau_10pct"])
            vid_tau = float(sidecar["calibrated_thresholds"]["video_tau_10pct"])

            seed_probs_list.append(probs)
            seed_crop_taus.append(crop_tau)
            seed_vid_taus.append(vid_tau)

            srec: dict = {"seed": seed, "checkpoint": ckpt_path.as_posix()}
            for sub_name, mask in subsets.items():
                sub_df = test_df[mask].reset_index(drop=True)
                sub_probs = probs[mask]
                cm, _, _, _, _ = compute_level_metrics(sub_df, sub_probs, crop_tau, is_video=False)
                vm, _, _, _, _ = compute_level_metrics(sub_df, sub_probs, vid_tau, is_video=True)
                srec[sub_name] = {"crop": cm, "video": vm}
            per_seed_records.append(srec)

            if design_name in ("baseline_C", "v3_C"):
                fx, fe = extract_c_stream_features(model, loader, device)
                perm_x = derangement_indices(len(fx), seed=100 + seed)
                perm_e = derangement_indices(len(fe), seed=200 + seed)
                ab_inputs = {
                    "full": (fx, fe),
                    "blank_X_zero": (torch.zeros_like(fx), fe),
                    "blank_enhX_zero": (fx, torch.zeros_like(fe)),
                    "swap_X_rand": (fx[perm_x], fe),
                    "swap_enhX_rand": (fx, fe[perm_e]),
                }
                eval_fn = eval_v3_from_features if design_name == "v3_C" else eval_c_from_features
                for sub_name, mask in subsets.items():
                    sub_y = test_df.loc[mask, "label"].to_numpy()
                    m_t = torch.from_numpy(mask)
                    for c_name, (vx, ve) in ab_inputs.items():
                        ab_runs[sub_name][c_name].append(
                            eval_fn(model, vx[m_t], ve[m_t], sub_y, crop_tau, device)
                        )

        ens_probs = np.mean(seed_probs_list, axis=0)
        ens_crop_tau = float(np.mean(seed_crop_taus))
        ens_vid_tau = float(np.mean(seed_vid_taus))

        design_out: dict = {"per_seed": per_seed_records, "summary": {}}
        metric_keys = [
            "acc_binary", "roc_auc_binary", "fpr_real", "fpr_enhanced_real",
            "fpr_gap_default", "fake_deg_recall", "fake_enh_recall",
            "cal_fake_recall", "cal_fpr_real", "cal_fpr_enhanced_real", "fpr_gap_cal",
        ]

        for sub_name, mask in subsets.items():
            sub_df = test_df[mask].reset_index(drop=True)
            sub_ens_probs = ens_probs[mask]
            b_vids = boot_vids_by_sub[sub_name]

            cm_ens, c_vids, c_y, c_preds, c_pf = compute_level_metrics(sub_df, sub_ens_probs, ens_crop_tau, is_video=False)
            c_ci = bootstrap_level_cis(c_vids, c_y, c_preds, c_pf, ens_crop_tau, b_vids, x_version=sub_df["x_version"].to_numpy())
            ens_p_fake_store[sub_name]["crop"][design_name] = (c_vids, c_y, c_pf)

            vm_ens, v_vids, v_y, v_preds, v_pf = compute_level_metrics(sub_df, sub_ens_probs, ens_vid_tau, is_video=True)
            v_ci = bootstrap_level_cis(v_vids, v_y, v_preds, v_pf, ens_vid_tau, b_vids, x_version=None)
            ens_p_fake_store[sub_name]["video"][design_name] = (v_vids, v_y, v_pf)

            design_out["summary"][sub_name] = {
                "crop": {
                    "per_seed_mean_sd": {k: mean_sd([r[sub_name]["crop"][k] for r in per_seed_records]) for k in metric_keys},
                    "ensemble": cm_ens,
                    "ensemble_ci": c_ci,
                },
                "video": {
                    "per_seed_mean_sd": {k: mean_sd([r[sub_name]["video"][k] for r in per_seed_records]) for k in metric_keys},
                    "ensemble": vm_ens,
                    "ensemble_ci": v_ci,
                },
            }

        results["designs"][design_name] = design_out

        if design_name in ("baseline_C", "v3_C"):
            results["ablations"][design_name] = {}
            for sub_name in subsets:
                results["ablations"][design_name][sub_name] = {
                    c_name: {
                        m: mean_sd([r[m] for r in ab_runs[sub_name][c_name]])
                        for m in ("fpr_real", "fpr_enhanced_real", "roc_auc_binary", "cal_fake_recall")
                    }
                    for c_name in ablation_cases
                }

    # Paired AUC differences (ensemble) with 95% cluster bootstrap CIs by video
    auc_pairs = [
        ("baseline_C", "baseline_A", "C - A"),
        ("v3_C", "baseline_A", "v3_C - A"),
        ("v3_C", "baseline_C", "v3_C - C"),
    ]
    for sub_name in subsets:
        results["paired_auc_differences"][sub_name] = {}
        b_vids = boot_vids_by_sub[sub_name]
        for lvl in ("crop", "video"):
            results["paired_auc_differences"][sub_name][lvl] = {}
            for d1, d2, label in auc_pairs:
                vids, y, pf1 = ens_p_fake_store[sub_name][lvl][d1]
                _, _, pf2 = ens_p_fake_store[sub_name][lvl][d2]
                yb = (y == "FAKE").astype(int)
                diff = float(roc_auc_score(yb, pf1) - roc_auc_score(yb, pf2))
                vid_to_idx = {v: np.where(vids == v)[0] for v in np.unique(vids)}
                b_diffs = []
                for sv in b_vids:
                    idx = np.concatenate([vid_to_idx[v] for v in sv])
                    b_diffs.append(float(roc_auc_score(yb[idx], pf1[idx]) - roc_auc_score(yb[idx], pf2[idx])))
                results["paired_auc_differences"][sub_name][lvl][label] = {
                    "diff": round(diff, 4),
                    "ci95": ci95(b_diffs),
                }

    out_path = Path("results/test_metrics.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    log_entry = {
        "date": results["date"],
        "config": {
            "script": "src.train.eval_final_test",
            "final": True,
            "designs": {k: [p.as_posix() for p in v] for k, v in DESIGNS.items()},
            "aggregation_rule": "mean",
            "test_counts": counts_info,
            "out_path": out_path.as_posix(),
        },
    }
    log_path = Path("results/test_runs.log")
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(log_entry) + "\n")

    print(f"\nSaved {out_path} and logged to {log_path}")
    for sub_name in ("all", "excl_low_id"):
        c_info = counts_info[sub_name]
        print(f"\n==================== FINAL TEST ({sub_name}: {c_info['total_crops']} crops, {c_info['unique_videos']} videos) ====================")
        for lvl in ("crop", "video"):
            print(f"\n--- {lvl.upper()} LEVEL ---")
            for dname in ("baseline_A", "baseline_C", "v3_C"):
                s = results["designs"][dname]["summary"][sub_name][lvl]
                ms, ens, ci = s["per_seed_mean_sd"], s["ensemble"], s["ensemble_ci"]
                print(
                    f"{dname:<10} | SeedMean±SD: AUC={ms['roc_auc_binary']['mean']:.4f}±{ms['roc_auc_binary']['sd']:.4f} "
                    f"Acc={ms['acc_binary']['mean']:.4f}±{ms['acc_binary']['sd']:.4f} "
                    f"FPR_R={ms['fpr_real']['mean']:.4f}±{ms['fpr_real']['sd']:.4f} "
                    f"FPR_ER={ms['fpr_enhanced_real']['mean']:.4f}±{ms['fpr_enhanced_real']['sd']:.4f} "
                    f"CalRec={ms['cal_fake_recall']['mean']:.4f}±{ms['cal_fake_recall']['sd']:.4f} "
                    f"F_deg={ms['fake_deg_recall']['mean']:.4f}±{ms['fake_deg_recall']['sd']:.4f} "
                    f"F_enh={ms['fake_enh_recall']['mean']:.4f}±{ms['fake_enh_recall']['sd']:.4f} "
                    f"Gap_def={ms['fpr_gap_default']['mean']:+.4f}±{ms['fpr_gap_default']['sd']:.4f} "
                    f"Gap_cal={ms['fpr_gap_cal']['mean']:+.4f}±{ms['fpr_gap_cal']['sd']:.4f}"
                )
                print(
                    f"{'':<10} | Ensemble   : AUC={ens['roc_auc_binary']:.4f} {ci['roc_auc_binary']} "
                    f"Acc={ens['acc_binary']:.4f} {ci['acc_binary']} "
                    f"FPR_R={ens['fpr_real']:.4f} {ci['fpr_real']} "
                    f"FPR_ER={ens['fpr_enhanced_real']:.4f} {ci['fpr_enhanced_real']} "
                    f"CalRec={ens['cal_fake_recall']:.4f} {ci['cal_fake_recall']} (tau={ens['tau']:.4f}) "
                    f"Gap_def={ens['fpr_gap_default']:+.4f} {ci['fpr_gap_default']} "
                    f"Gap_cal={ens['fpr_gap_cal']:+.4f} {ci['fpr_gap_cal']}"
                )
            print(f"--- Paired AUC Differences ({lvl.upper()}) ---")
            for label, val in results["paired_auc_differences"][sub_name][lvl].items():
                print(f"  {label:<8}: {val['diff']:+.4f} {val['ci95']}")


if __name__ == "__main__":
    main()
