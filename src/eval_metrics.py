"""Shared v2 evaluation, video aggregation, threshold calibration, pair-bootstrap, and reliance helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from src.data import CLASSES_3, PairDataset, PairedTransform, default_num_workers
from src.models import build_v2_model


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x.astype(np.float64), -50.0, 50.0)))


def compute_eer(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Compute (eer, eer_threshold) from ROC curve via linear crossing interpolation."""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    idx = int(np.argmin(np.abs(diff)))
    eer = float(0.5 * (fpr[idx] + fnr[idx]))
    # Linear interpolation when sign flips across adjacent points
    for i in range(len(diff) - 1):
        if diff[i] <= 0.0 <= diff[i + 1] or diff[i] >= 0.0 >= diff[i + 1]:
            denom = abs(diff[i]) + abs(diff[i + 1])
            if denom > 1e-12:
                w = abs(diff[i]) / denom
                eer_interp = float((1.0 - w) * fpr[i] + w * fpr[i + 1])
                thr_interp = float((1.0 - w) * thresholds[i] + w * thresholds[i + 1])
                return eer_interp, thr_interp
    return eer, float(thresholds[idx])


def find_youden_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Return threshold maximizing Youden's J = TPR - FPR (ignoring infinite initial threshold)."""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    j = tpr[finite] - fpr[finite]
    best_idx = int(np.argmax(j))
    return float(thresholds[finite][best_idx])


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute video/crop binary metrics matching sklearn definitions."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=np.float64)

    auc = float(roc_auc_score(y_arr, p_arr))
    ap = float(average_precision_score(y_arr, p_arr))
    eer, _ = compute_eer(y_arr, p_arr)
    acc = float(accuracy_score(y_arr, (p_arr >= threshold).astype(int)))

    fpr, tpr, _ = roc_curve(y_arr, p_arr)
    mask_tpr95 = tpr >= 0.95
    fpr_at_tpr95 = float(np.min(fpr[mask_tpr95])) if mask_tpr95.any() else 1.0
    mask_fpr1 = fpr <= 0.01
    tpr_at_fpr1pct = float(np.max(tpr[mask_fpr1])) if mask_fpr1.any() else 0.0

    return {
        "auc": round(auc, 6),
        "ap": round(ap, 6),
        "eer": round(eer, 6),
        "acc": round(acc, 6),
        "fpr_at_tpr95": round(fpr_at_tpr95, 6),
        "tpr_at_fpr1pct": round(tpr_at_fpr1pct, 6),
    }


def aggregate_crops_to_videos(
    df_meta: pd.DataFrame,
    logits: np.ndarray,
    logits_3: np.ndarray,
    agg: str = "mean",
    top_k: int = 4,
) -> pd.DataFrame:
    """Aggregate crop logits to (video_id, u) level using mean or top-4 mean."""
    work = pd.DataFrame(
        {
            "video_id": df_meta["video_id"].astype(str).to_numpy(),
            "pair_id": df_meta["pair_id"].astype(str).to_numpy(),
            "label": df_meta["label"].astype(str).to_numpy(),
            "class3": df_meta["class3"].astype(str).to_numpy(),
            "u": df_meta["u"].astype(int).to_numpy(),
            "severity": df_meta["severity"].astype(str).to_numpy(),
            "logit": logits.astype(np.float64),
            "l3_0": logits_3[:, 0].astype(np.float64),
            "l3_1": logits_3[:, 1].astype(np.float64),
            "l3_2": logits_3[:, 2].astype(np.float64),
        }
    )

    rows = []
    for (vid, u_val), grp in work.groupby(["video_id", "u"], sort=False):
        arr = grp["logit"].to_numpy()
        if agg == "mean":
            v_logit = float(np.mean(arr))
        elif agg == "top4_mean":
            k = min(top_k, len(arr))
            v_logit = float(np.mean(np.sort(arr)[-k:]))
        else:
            raise ValueError(f"Unsupported aggregation rule: {agg}")
        v_prob = float(sigmoid_np(np.array([v_logit]))[0])
        l3 = grp[["l3_0", "l3_1", "l3_2"]].mean(axis=0).to_numpy()
        rows.append(
            {
                "video_id": vid,
                "pair_id": grp["pair_id"].iloc[0],
                "label": grp["label"].iloc[0],
                "y": 1 if grp["label"].iloc[0] == "FAKE" else 0,
                "class3": grp["class3"].iloc[0],
                "u": int(u_val),
                "severity": grp["severity"].iloc[0],
                "logit": v_logit,
                "prob": v_prob,
                "pred_class3": CLASSES_3[int(np.argmax(l3))],
            }
        )
    return pd.DataFrame(rows)


def compute_breakdowns(vid_df: pd.DataFrame, threshold: float) -> dict[str, Any]:
    """Compute enhancement gap, fake(u=0 vs u=1), 3-class accuracy, and severity breakdown."""
    preds = (vid_df["prob"].to_numpy() >= threshold).astype(int)
    y = vid_df["y"].to_numpy()
    u = vid_df["u"].to_numpy()

    r_u0 = preds[(y == 0) & (u == 0)]
    r_u1 = preds[(y == 0) & (u == 1)]
    f_u0 = preds[(y == 1) & (u == 0)]
    f_u1 = preds[(y == 1) & (u == 1)]

    fpr_r_u0 = float(r_u0.mean()) if len(r_u0) else float("nan")
    fpr_r_u1 = float(r_u1.mean()) if len(r_u1) else float("nan")
    enh_gap = float(fpr_r_u1 - fpr_r_u0) if (len(r_u0) and len(r_u1)) else float("nan")

    rec_f_u0 = float(f_u0.mean()) if len(f_u0) else float("nan")
    rec_f_u1 = float(f_u1.mean()) if len(f_u1) else float("nan")
    cls3_acc = float(accuracy_score(vid_df["class3"].to_numpy(), vid_df["pred_class3"].to_numpy()))

    by_severity = {}
    for sev, grp in vid_df.groupby("severity", sort=True):
        if grp["y"].nunique() == 2:
            by_severity[str(sev)] = compute_binary_metrics(grp["y"].to_numpy(), grp["prob"].to_numpy(), threshold)

    return {
        "real_u0_fpr": round(fpr_r_u0, 6),
        "real_u1_fpr": round(fpr_r_u1, 6),
        "enhancement_gap": round(enh_gap, 6),
        "fake_u0_recall": round(rec_f_u0, 6),
        "fake_u1_recall": round(rec_f_u1, 6),
        "cls3_acc": round(cls3_acc, 6),
        "by_severity": by_severity,
    }


def sample_bootstrap_pairs(
    pair_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> list[np.ndarray]:
    """Generate identical pair-level bootstrap resamples across all models."""
    rng = np.random.default_rng(seed)
    unique_pairs = np.unique(pair_ids)
    return [rng.choice(unique_pairs, size=len(unique_pairs), replace=True) for _ in range(n_boot)]


def pair_bootstrap_ci(
    vid_df: pd.DataFrame,
    threshold: float,
    boot_pairs: list[np.ndarray],
) -> dict[str, list[float]]:
    """Compute 95% pair-level bootstrap CIs keeping all videos of a sampled pair together."""
    pair_col = vid_df["pair_id"].to_numpy()
    pair_to_idx = {p: np.where(pair_col == p)[0] for p in np.unique(pair_col)}

    y = vid_df["y"].to_numpy()
    u = vid_df["u"].to_numpy()
    probs = vid_df["prob"].to_numpy()
    preds = (probs >= threshold).astype(int)

    aucs, aps, accs, gaps, f_u0, f_u1 = [], [], [], [], [], []
    for sp in boot_pairs:
        idx = np.concatenate([pair_to_idx[p] for p in sp])
        yb = y[idx]
        pb = probs[idx]
        pr = preds[idx]
        ub = u[idx]
        if len(np.unique(yb)) == 2:
            aucs.append(float(roc_auc_score(yb, pb)))
            aps.append(float(average_precision_score(yb, pb)))
        accs.append(float(accuracy_score(yb, pr)))
        m_r0 = (yb == 0) & (ub == 0)
        m_r1 = (yb == 0) & (ub == 1)
        if m_r0.any() and m_r1.any():
            gaps.append(float(pr[m_r1].mean() - pr[m_r0].mean()))
            f_u0.append(float(pr[m_r0].mean()))
            f_u1.append(float(pr[m_r1].mean()))

    def _ci(arr: list[float]) -> list[float]:
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    return {
        "auc_ci95": _ci(aucs),
        "ap_ci95": _ci(aps),
        "acc_ci95": _ci(accs),
        "enhancement_gap_ci95": _ci(gaps),
        "real_u0_fpr_ci95": _ci(f_u0),
        "real_u1_fpr_ci95": _ci(f_u1),
    }


def paired_auc_diff_bootstrap(
    vid_df_1: pd.DataFrame,
    vid_df_2: pd.DataFrame,
    boot_pairs: list[np.ndarray],
) -> dict[str, Any]:
    """Compute paired-bootstrap 95% CI for AUC(model_1) - AUC(model_2) on identical pair resamples."""
    assert (vid_df_1["video_id"].to_numpy() == vid_df_2["video_id"].to_numpy()).all()
    assert (vid_df_1["u"].to_numpy() == vid_df_2["u"].to_numpy()).all()
    pair_col = vid_df_1["pair_id"].to_numpy()
    pair_to_idx = {p: np.where(pair_col == p)[0] for p in np.unique(pair_col)}

    y = vid_df_1["y"].to_numpy()
    p1 = vid_df_1["prob"].to_numpy()
    p2 = vid_df_2["prob"].to_numpy()
    point_diff = float(roc_auc_score(y, p1) - roc_auc_score(y, p2))

    diffs = []
    for sp in boot_pairs:
        idx = np.concatenate([pair_to_idx[p] for p in sp])
        yb = y[idx]
        if len(np.unique(yb)) == 2:
            diffs.append(float(roc_auc_score(yb, p1[idx]) - roc_auc_score(yb, p2[idx])))

    ci = [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]
    includes_zero = bool(ci[0] <= 0.0 <= ci[1])
    return {
        "diff": round(point_diff, 4),
        "ci95": ci,
        "includes_zero": includes_zero,
    }


def load_v2_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    """Load model and config from a v2 checkpoint best.pt."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_v2_model(
        arch=cfg["arch"],
        fusion=cfg.get("fusion", "late"),
        backbone=cfg.get("backbone", "efficientnet_b0"),
        pretrained=False,
        share_encoder=bool(cfg.get("share_encoder", False)),
        use_aux_heads=bool(cfg.get("use_aux_heads", True)),
        stream_dropout=float(cfg.get("stream_dropout", 0.15)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device=device, memory_format=torch.channels_last).eval()
    return model, cfg


def derangement_indices(n: int, seed: int) -> np.ndarray:
    """Random permutation of 0..n-1 with no fixed points."""
    rng = np.random.default_rng(seed)
    perm = np.arange(n)
    if n <= 1:
        return perm
    while True:
        rng.shuffle(perm)
        if not np.any(perm == np.arange(n)):
            return perm


@torch.no_grad()
def predict_dataset(
    model: torch.nn.Module,
    df: pd.DataFrame,
    device: torch.device,
    include_residual: bool,
    batch_size: int = 32,
    num_workers: int | None = None,
    mode: str = "normal",
    perm: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on df. mode in {'normal', 'shuffle_e', 'shuffle_d', 'd_d'}."""
    if num_workers is None:
        num_workers = min(4, default_num_workers())

    work_df = df.reset_index(drop=True).copy()
    if mode == "shuffle_e":
        assert perm is not None
        work_df["path_e"] = work_df["path_e"].iloc[perm].to_numpy()
    elif mode == "shuffle_d":
        assert perm is not None
        work_df["path_d"] = work_df["path_d"].iloc[perm].to_numpy()
    elif mode == "d_d":
        work_df["path_e"] = work_df["path_d"]
    elif mode != "normal":
        raise ValueError(f"Unknown stream mode: {mode}")

    ds = PairDataset(
        work_df,
        transform=PairedTransform(is_train=False),
        include_residual=include_residual,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    use_amp = device.type == "cuda"
    logits_list, l3_list = [], []
    for batch in loader:
        d = batch["d"].to(device, memory_format=torch.channels_last, non_blocking=True)
        e = batch["e"].to(device, memory_format=torch.channels_last, non_blocking=True)
        r = batch["r"].to(device, memory_format=torch.channels_last, non_blocking=True) if "r" in batch else None
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(d, e, r)
        logits_list.append(out["logit"].squeeze(1).float().cpu().numpy())
        l3_list.append(out["logits_3"].float().cpu().numpy())

    return np.concatenate(logits_list, axis=0), np.concatenate(l3_list, axis=0)


def mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": round(float(arr.mean()), 4), "sd": round(sd, 4)}


def compute_config_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
