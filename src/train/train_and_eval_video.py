"""Train and evaluate video Models A, B, and C across seeds [0, 1, 2].

Reads data/enhanced/dataset.csv (verifying splits match manifest.csv).
Trains Models A (X), B (enhance(X)), and C (X + enhance(X)) with efficientnet_b0
(only blocks[-1], conv_head, bn2, and MLP head unfrozen; fp16; batch_size=16;
backbone_lr=3e-5, head_lr=3e-4; early stopping on val_loss).

Evaluates on test twice:
  - all        : all test crops (primary)
  - excl_low_id: test crops with low_id == False (sensitivity only)

Includes:
  - Crop-level and video-level metrics (mean ± sd over seeds 0, 1, 2)
  - Separate recall/accuracy on FAKE (deg) and FAKE (enh)
  - Cluster bootstrap 95% CIs by video (1000 resamples)
  - 10% combined-FPR validation-calibrated threshold on test (crop & video)
  - Model C stream ablations (zeroing and random-sample swapping)
  - Single-feature MAD(X, enhance(X)) -> LogisticRegression baseline

Saves results to results/video_metrics.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.image_pipeline.ablation_and_gradcam import derangement_indices, eval_c_from_features, extract_c_stream_features
from src.image_pipeline.eval_baseline_ci import CLASSES, N_BOOT, compute_metrics
from src.image_pipeline.finetune import PairDataset
from src.image_pipeline.robustness import BATCH_SIZE, SEEDS, mean_sd, train_one_seed


FAKE_IDX = CLASSES.index("FAKE")


def aggregate_video_probs(
    df_sub: pd.DataFrame, probs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate frame-level probabilities to (video, label) level via mean pooling."""
    work = df_sub[["video", "label"]].copy()
    for i, c in enumerate(CLASSES):
        work[f"p_{c}"] = probs[:, i]
    grouped = work.groupby(["video", "label"], sort=False)[[f"p_{c}" for c in CLASSES]].mean().reset_index()
    v_probs = grouped[[f"p_{c}" for c in CLASSES]].to_numpy()
    v_preds = np.array([CLASSES[i] for i in v_probs.argmax(axis=1)])
    v_y = grouped["label"].to_numpy()
    v_videos = grouped["video"].to_numpy()
    return v_y, v_preds, v_probs, v_videos


def cluster_bootstrap_by_video(
    videos: np.ndarray,
    y_true: np.ndarray,
    preds: np.ndarray,
    fake_prob: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Cluster bootstrap resampling unique video IDs with replacement."""
    rng = np.random.default_rng(seed)
    unique_vids = np.unique(videos)
    vid_to_idx = {v: np.where(videos == v)[0] for v in unique_vids}

    accs, aucs, fprs = [], [], []
    for _ in range(n_boot):
        sampled_vids = rng.choice(unique_vids, size=len(unique_vids), replace=True)
        idx = np.concatenate([vid_to_idx[v] for v in sampled_vids])

        yt = y_true[idx]
        pr = preds[idx]
        fp = fake_prob[idx]
        yb = (yt == "FAKE").astype(int)
        pb = (pr == "FAKE").astype(int)

        accs.append(float(accuracy_score(yb, pb)))
        if len(np.unique(yb)) == 2:
            aucs.append(float(roc_auc_score(yb, fp)))
        em = yt == "ENHANCED-REAL"
        if em.any():
            fprs.append(float((pr[em] == "FAKE").mean()))

    return {
        "acc_binary": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
        "roc_auc_binary": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "fpr_enhanced_real": [round(float(np.percentile(fprs, 2.5)), 4), round(float(np.percentile(fprs, 97.5)), 4)],
    }


def eval_calibrated(
    val_y: np.ndarray,
    val_probs: np.ndarray,
    test_y: np.ndarray,
    test_probs: np.ndarray,
) -> dict[str, float]:
    val_score = val_probs[:, FAKE_IDX]
    tau = float(np.quantile(val_score[val_y != "FAKE"], 0.90))
    test_score = test_probs[:, FAKE_IDX]
    pred = test_score >= tau
    return {
        "threshold": round(tau, 4),
        "fake_recall": float(pred[test_y == "FAKE"].mean()),
        "fpr_real": float(pred[test_y == "REAL"].mean()),
        "fpr_enhanced_real": float(pred[test_y == "ENHANCED-REAL"].mean()),
    }


def fake_subset_recall(sub_df: pd.DataFrame, preds: np.ndarray) -> dict[str, float]:
    """Compute recall (=accuracy on subset) separately for FAKE (deg) and FAKE (enh)."""
    out = {}
    for ver in ("deg", "enh"):
        m = ((sub_df["label"] == "FAKE") & (sub_df["x_version"] == ver)).to_numpy()
        out[f"fake_{ver}_recall"] = float((preds[m] == "FAKE").mean()) if m.any() else float("nan")
    return out


def compute_mad(x_path: str, x_enh_path: str) -> float:
    a = cv2.imread(x_path, cv2.IMREAD_COLOR)
    b = cv2.imread(x_enh_path, cv2.IMREAD_COLOR)
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def run_pixel_diff_baseline(split_dfs: dict[str, pd.DataFrame], subsets: dict[str, np.ndarray]) -> dict:
    """Single-feature LogisticRegression on MAD(X, enhance(X)) predicting FAKE vs not-FAKE."""
    mad_by_split = {
        sp: np.array([compute_mad(r.x_path, r.x_enh_path) for r in sdf.itertuples(index=False)], dtype=np.float32)[:, None]
        for sp, sdf in split_dfs.items()
    }
    y_train_bin = (split_dfs["train"]["label"] == "FAKE").astype(int).to_numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    clf.fit(mad_by_split["train"], y_train_bin)

    test_df = split_dfs["test"]
    test_probs_bin = clf.predict_proba(mad_by_split["test"])[:, 1]
    test_preds = np.where(test_probs_bin >= 0.5, "FAKE", "REAL")

    out: dict = {}
    for sub_name, mask in subsets.items():
        sub_df = test_df[mask].reset_index(drop=True)
        sub_y = sub_df["label"].to_numpy()
        sub_preds = test_preds[mask]
        sub_prob = test_probs_bin[mask]
        sub_vids = sub_df["video"].to_numpy()

        y_bin = (sub_y == "FAKE").astype(int)
        p_bin = (sub_preds == "FAKE").astype(int)
        crop_metrics = {
            "acc_binary": round(float(accuracy_score(y_bin, p_bin)), 4),
            "roc_auc_binary": round(float(roc_auc_score(y_bin, sub_prob)), 4),
            "fpr_real": round(float((sub_preds[sub_y == "REAL"] == "FAKE").mean()), 4),
            "fpr_enhanced_real": round(float((sub_preds[sub_y == "ENHANCED-REAL"] == "FAKE").mean()), 4),
            **{k: round(v, 4) for k, v in fake_subset_recall(sub_df, sub_preds).items()},
        }
        crop_ci = cluster_bootstrap_by_video(sub_vids, sub_y, sub_preds, sub_prob)
        out[sub_name] = {"crop": crop_metrics, "crop_cluster_ci": crop_ci}
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv("data/enhanced/dataset.csv")
    man = pd.read_csv("manifest.csv").set_index("path")["split"].to_dict()
    assert (df["video"].map(man) == df["split"]).all(), "dataset.csv splits do not match manifest.csv"

    tmp_backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
    transform = timm.data.create_transform(**timm.data.resolve_model_data_config(tmp_backbone), is_training=False)

    split_dfs = {sp: df[df["split"] == sp].reset_index(drop=True) for sp in ("train", "val", "test")}
    loaders = {
        sp: DataLoader(
            PairDataset(split_dfs[sp], transform),
            batch_size=BATCH_SIZE,
            shuffle=(sp == "train"),
            num_workers=4,
            pin_memory=True,
        )
        for sp in ("train", "val", "test")
    }
    train_loaders = {"train": loaders["train"], "valid": loaders["val"], "test": loaders["test"]}

    test_df = split_dfs["test"]
    val_df = split_dfs["val"]
    keep_mask = (~test_df["low_id"]).to_numpy()
    subsets = {"all": np.ones(len(test_df), dtype=bool), "excl_low_id": keep_mask}

    results: dict = {
        "seeds": SEEDS,
        "n_test_all": int(len(test_df)),
        "n_test_excl_low_id": int(keep_mask.sum()),
        "pixel_diff_baseline": run_pixel_diff_baseline(split_dfs, subsets),
        "models": {},
        "model_c_ablation": {},
    }

    ablation_cases = ["full", "blank_X_zero", "blank_enhX_zero", "swap_X_rand", "swap_enhX_rand"]
    c_ablation: dict[str, dict[str, list[dict[str, float]]]] = {
        sub: {c: [] for c in ablation_cases} for sub in subsets
    }

    for variant, model_name in [("A", "Model_A_X"), ("B", "Model_B_enhX"), ("C", "Model_C_both")]:
        per_seed = []
        test_probs_seeds = []

        for seed in SEEDS:
            print(f"[{model_name}] Training seed={seed}...")
            model, val_probs, _, test_probs = train_one_seed(variant, seed, train_loaders, device)
            test_probs_seeds.append(test_probs)

            seed_rec: dict = {"seed": seed}
            v_val_y, _, v_val_probs, _ = aggregate_video_probs(val_df, val_probs)

            for sub_name, mask in subsets.items():
                sub_df = test_df[mask].reset_index(drop=True)
                sub_probs = test_probs[mask]
                sub_preds = np.array([CLASSES[i] for i in sub_probs.argmax(axis=1)])
                sub_y = sub_df["label"].to_numpy()

                crop_m = {
                    **compute_metrics(sub_y, sub_preds, sub_probs[:, FAKE_IDX]),
                    **fake_subset_recall(sub_df, sub_preds),
                }
                crop_cal = eval_calibrated(val_df["label"].to_numpy(), val_probs, sub_y, sub_probs)

                v_y, v_preds, v_probs, _ = aggregate_video_probs(sub_df, sub_probs)
                vid_m = compute_metrics(v_y, v_preds, v_probs[:, FAKE_IDX])
                vid_cal = eval_calibrated(v_val_y, v_val_probs, v_y, v_probs)

                # Video-level FAKE (deg) vs FAKE (enh) recall
                v_fake_sub = {}
                for ver in ("deg", "enh"):
                    ver_df = sub_df[(sub_df["label"] != "FAKE") | (sub_df["x_version"] == ver)].reset_index(drop=True)
                    ver_probs = sub_probs[((sub_df["label"] != "FAKE") | (sub_df["x_version"] == ver)).to_numpy()]
                    vy, vp, _, _ = aggregate_video_probs(ver_df, ver_probs)
                    v_fake_sub[f"fake_{ver}_recall"] = float((vp[vy == "FAKE"] == "FAKE").mean())

                seed_rec[sub_name] = {
                    "crop": crop_m,
                    "crop_cal": crop_cal,
                    "video": {**vid_m, **v_fake_sub},
                    "video_cal": vid_cal,
                }
            per_seed.append(seed_rec)

            if variant == "C":
                fx, fe = extract_c_stream_features(model, loaders["test"], device)
                tau_c = float(np.quantile(val_probs[val_df["label"].to_numpy() != "FAKE", FAKE_IDX], 0.90))
                perm_x = derangement_indices(len(fx), seed=100 + seed)
                perm_e = derangement_indices(len(fe), seed=200 + seed)
                ab_inputs = {
                    "full": (fx, fe),
                    "blank_X_zero": (torch.zeros_like(fx), fe),
                    "blank_enhX_zero": (fx, torch.zeros_like(fe)),
                    "swap_X_rand": (fx[perm_x], fe),
                    "swap_enhX_rand": (fx, fe[perm_e]),
                }
                for sub_name, mask in subsets.items():
                    sub_y = test_df.loc[mask, "label"].to_numpy()
                    m_t = torch.from_numpy(mask)
                    for c_name, (vx, ve) in ab_inputs.items():
                        c_ablation[sub_name][c_name].append(
                            eval_c_from_features(model, vx[m_t], ve[m_t], sub_y, tau_c, device)
                        )

        mean_test_probs = np.mean(test_probs_seeds, axis=0)
        summary: dict = {}
        cluster_ci: dict = {}

        for sub_name, mask in subsets.items():
            sub_df = test_df[mask].reset_index(drop=True)
            sub_y = sub_df["label"].to_numpy()
            sub_vids = sub_df["video"].to_numpy()

            summary[sub_name] = {}
            for lvl in ("crop", "video"):
                summary[sub_name][lvl] = {
                    m: mean_sd([r[sub_name][lvl][m] for r in per_seed])
                    for m in ("acc_binary", "roc_auc_binary", "fpr_real", "fpr_enhanced_real", "fake_deg_recall", "fake_enh_recall")
                }
            for lvl_cal in ("crop_cal", "video_cal"):
                summary[sub_name][lvl_cal] = {
                    m: mean_sd([r[sub_name][lvl_cal][m] for r in per_seed])
                    for m in ("threshold", "fake_recall", "fpr_real", "fpr_enhanced_real")
                }

            ens_crop_probs = mean_test_probs[mask]
            ens_crop_preds = np.array([CLASSES[i] for i in ens_crop_probs.argmax(axis=1)])
            v_y, v_preds, v_probs, v_vids = aggregate_video_probs(sub_df, ens_crop_probs)

            cluster_ci[sub_name] = {
                "crop": cluster_bootstrap_by_video(sub_vids, sub_y, ens_crop_preds, ens_crop_probs[:, FAKE_IDX]),
                "video": cluster_bootstrap_by_video(v_vids, v_y, v_preds, v_probs[:, FAKE_IDX]),
            }

        results["models"][model_name] = {
            "per_seed": per_seed,
            "summary": summary,
            "cluster_bootstrap_ci": cluster_ci,
        }

    for sub_name in subsets:
        results["model_c_ablation"][sub_name] = {}
        for c_name in ablation_cases:
            runs = c_ablation[sub_name][c_name]
            results["model_c_ablation"][sub_name][c_name] = {
                m: mean_sd([r[m] for r in runs])
                for m in ("fpr_real", "fpr_enhanced_real", "roc_auc_binary", "cal_fake_recall")
            }

    out_path = Path("results/video_metrics.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for sub_name in ("all", "excl_low_id"):
        print(f"\n==================== TEST ({sub_name}) ====================")
        pd_b = results["pixel_diff_baseline"][sub_name]["crop"]
        pd_ci = results["pixel_diff_baseline"][sub_name]["crop_cluster_ci"]
        print(
            f"[MAD(X,enhX) LR] BinAcc={pd_b['acc_binary']:.4f} {pd_ci['acc_binary']} | "
            f"AUC={pd_b['roc_auc_binary']:.4f} {pd_ci['roc_auc_binary']} | "
            f"FPR_R={pd_b['fpr_real']:.4f} | FPR_ER={pd_b['fpr_enhanced_real']:.4f} {pd_ci['fpr_enhanced_real']} | "
            f"FAKE_deg={pd_b['fake_deg_recall']:.4f} | FAKE_enh={pd_b['fake_enh_recall']:.4f}"
        )
        for lvl in ("crop", "video"):
            print(f"\n--- {lvl.upper()} LEVEL (mean ± sd over seeds 0,1,2) ---")
            for name, info in results["models"].items():
                s = info["summary"][sub_name][lvl]
                ci = info["cluster_bootstrap_ci"][sub_name][lvl]
                print(
                    f"{name:<14} BinAcc={s['acc_binary']['mean']:.4f}±{s['acc_binary']['sd']:.4f} {ci['acc_binary']} | "
                    f"AUC={s['roc_auc_binary']['mean']:.4f}±{s['roc_auc_binary']['sd']:.4f} {ci['roc_auc_binary']} | "
                    f"FPR_R={s['fpr_real']['mean']:.4f}±{s['fpr_real']['sd']:.4f} | "
                    f"FPR_ER={s['fpr_enhanced_real']['mean']:.4f}±{s['fpr_enhanced_real']['sd']:.4f} {ci['fpr_enhanced_real']} | "
                    f"FAKE_deg={s['fake_deg_recall']['mean']:.4f}±{s['fake_deg_recall']['sd']:.4f} | "
                    f"FAKE_enh={s['fake_enh_recall']['mean']:.4f}±{s['fake_enh_recall']['sd']:.4f}"
                )

            cal_key = f"{lvl}_cal"
            print(f"--- {lvl.upper()} CALIBRATED (10% valid combined FPR) ---")
            for name, info in results["models"].items():
                c = info["summary"][sub_name][cal_key]
                print(
                    f"{name:<14} tau={c['threshold']['mean']:.4f} | "
                    f"FakeRec={c['fake_recall']['mean']:.4f}±{c['fake_recall']['sd']:.4f} | "
                    f"FPR_R={c['fpr_real']['mean']:.4f}±{c['fpr_real']['sd']:.4f} | "
                    f"FPR_ER={c['fpr_enhanced_real']['mean']:.4f}±{c['fpr_enhanced_real']['sd']:.4f}"
                )

        print(f"\n--- MODEL C ABLATION ({sub_name}) ---")
        for c_name, vals in results["model_c_ablation"][sub_name].items():
            print(
                f"{c_name:<17} FPR_R={vals['fpr_real']['mean']:.4f}±{vals['fpr_real']['sd']:.4f} | "
                f"FPR_ER={vals['fpr_enhanced_real']['mean']:.4f}±{vals['fpr_enhanced_real']['sd']:.4f} | "
                f"AUC={vals['roc_auc_binary']['mean']:.4f}±{vals['roc_auc_binary']['sd']:.4f} | "
                f"CalFakeRec={vals['cal_fake_recall']['mean']:.4f}±{vals['cal_fake_recall']['sd']:.4f}"
            )

    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
