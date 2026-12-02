"""v2 Training script for Models A, B, and C (late, resid, early).

Features:
  - Loss: BCEWithLogitsLoss (label smoothing 0.05) + 0.3 * 3-class CE (+ 0.3 * (L_d + L_e) for C)
  - AdamW (lr 1e-4 backbone / 1e-3 heads, wd 1e-2), 1-epoch linear warmup + cosine decay
  - EMA weights, gradient clipping (1.0), fp16 autocast, channels_last
  - Early stopping on validation VIDEO-level ROC-AUC (grouped by video_id, u)
  - Screening + multi-seed orchestration (--speed-mode / --run-all / --smoke)

Usage:
  python -m scripts.train --smoke
  python -m scripts.train --run-all --speed-mode
  python -m scripts.train --arch C --fusion resid --seed 0 --epochs 12 --patience 3
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import random
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from src.data import (
    CLASSES_3,
    GroupBalancedSampler,
    PairDataset,
    PairedTransform,
    default_num_workers,
)
from src.models import build_v2_model, count_parameters


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelEMA:
    """Exponential moving average of model parameters and buffers with warmup decay."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.ema = deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.base_decay = float(decay)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.base_decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)


def compute_v2_loss(
    outputs: dict[str, torch.Tensor | None],
    y: torch.Tensor,
    class3: torch.Tensor,
    label_smoothing: float = 0.05,
    cls3_weight: float = 0.3,
    aux_stream_weight: float = 0.3,
) -> torch.Tensor:
    """Primary smoothed BCE + 0.3 * 3-class CE + optional 0.3 * (L_d + L_e) for Model C."""
    y_smooth = y * (1.0 - label_smoothing) + 0.5 * label_smoothing

    def _head_loss(logit_b: torch.Tensor, logits_3: torch.Tensor) -> torch.Tensor:
        l_bin = F.binary_cross_entropy_with_logits(logit_b.squeeze(1), y_smooth)
        l_3 = F.cross_entropy(logits_3, class3)
        return l_bin + cls3_weight * l_3

    total = _head_loss(outputs["logit"], outputs["logits_3"])  # type: ignore[arg-type]

    if outputs["aux_d_logit"] is not None and outputs["aux_e_logit"] is not None:
        l_d = _head_loss(outputs["aux_d_logit"], outputs["aux_d_3"])  # type: ignore[arg-type]
        l_e = _head_loss(outputs["aux_e_logit"], outputs["aux_e_3"])  # type: ignore[arg-type]
        total = total + aux_stream_weight * (l_d + l_e)
    return total


def aggregate_video_logits(
    df_meta: pd.DataFrame,
    logits: np.ndarray,
    logits_3: np.ndarray,
    agg: str = "mean",
    top_k: int = 4,
) -> pd.DataFrame:
    """Aggregate crop logits to (video_id, u) level."""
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

    def _pool(arr: np.ndarray) -> float:
        if agg == "mean":
            return float(np.mean(arr))
        if agg == "top4_mean":
            k = min(top_k, len(arr))
            return float(np.mean(np.sort(arr)[-k:]))
        raise ValueError(f"Unknown agg: {agg}")

    rows = []
    for (vid, u_val), grp in work.groupby(["video_id", "u"], sort=False):
        v_logit = _pool(grp["logit"].to_numpy())
        v_prob = float(1.0 / (1.0 + np.exp(-np.clip(v_logit, -50.0, 50.0))))
        l3 = grp[["l3_0", "l3_1", "l3_2"]].mean(axis=0).to_numpy()
        c3_pred = CLASSES_3[int(np.argmax(l3))]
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
                "pred_class3": c3_pred,
            }
        )
    return pd.DataFrame(rows)


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_loader: DataLoader,
    val_df: pd.DataFrame,
    device: torch.device,
) -> dict[str, Any]:
    """Run inference on val loader and compute video-level and crop-level metrics."""
    model.eval()
    use_amp = device.type == "cuda"
    all_logits = []
    all_logits_3 = []

    for batch in val_loader:
        d = batch["d"].to(device, memory_format=torch.channels_last, non_blocking=True)
        e = batch["e"].to(device, memory_format=torch.channels_last, non_blocking=True)
        r = batch["r"].to(device, memory_format=torch.channels_last, non_blocking=True) if "r" in batch else None
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(d, e, r)
        all_logits.append(out["logit"].squeeze(1).float().cpu().numpy())
        all_logits_3.append(out["logits_3"].float().cpu().numpy())

    logits = np.concatenate(all_logits, axis=0)
    logits_3 = np.concatenate(all_logits_3, axis=0)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
    y_crop = (val_df["label"].astype(str) == "FAKE").astype(int).to_numpy()
    crop_auc = float(roc_auc_score(y_crop, probs)) if len(np.unique(y_crop)) == 2 else 0.5

    vid_df = aggregate_video_logits(val_df, logits, logits_3, agg="mean")
    vid_y = vid_df["y"].to_numpy()
    vid_prob = vid_df["prob"].to_numpy()
    vid_auc = float(roc_auc_score(vid_y, vid_prob)) if len(np.unique(vid_y)) == 2 else 0.5

    real_u0 = vid_df[(vid_df["y"] == 0) & (vid_df["u"] == 0)]["prob"].to_numpy()
    real_u1 = vid_df[(vid_df["y"] == 0) & (vid_df["u"] == 1)]["prob"].to_numpy()
    fpr_u0_05 = float((real_u0 >= 0.5).mean()) if len(real_u0) else 0.0
    fpr_u1_05 = float((real_u1 >= 0.5).mean()) if len(real_u1) else 0.0

    cls3_acc = float(accuracy_score(vid_df["class3"].to_numpy(), vid_df["pred_class3"].to_numpy()))
    return {
        "val_video_auc": round(vid_auc, 6),
        "val_crop_auc": round(crop_auc, 6),
        "val_fpr_real_u0_05": round(fpr_u0_05, 4),
        "val_fpr_real_u1_05": round(fpr_u1_05, 4),
        "val_enh_gap_05": round(fpr_u1_05 - fpr_u0_05, 4),
        "val_video_cls3_acc": round(cls3_acc, 4),
    }


def make_param_groups(model: nn.Module, backbone_lr: float, head_lr: float) -> list[dict]:
    backbone_params = []
    head_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder") or name.startswith("resid_encoder"):
            backbone_params.append(p)
        else:
            head_params.append(p)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    return groups


def train_single_run(
    run_name: str,
    arch: str,
    fusion: str,
    seed: int,
    cache_manifest: Path,
    out_root: Path,
    epochs: int = 12,
    patience: int = 3,
    batch_size: int = 32,
    num_workers: int | None = None,
    backbone_lr: float = 1e-4,
    head_lr: float = 1e-3,
    weight_decay: float = 1e-2,
    share_encoder: bool = False,
    use_aux_heads: bool = True,
    stream_dropout: float = 0.15,
    backbone: str = "efficientnet_b0",
    pretrained: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train one (arch, fusion, seed) run with early stopping on video-level val AUC."""
    ckpt_dir = out_root / "checkpoints" / run_name
    best_pt = ckpt_dir / "best.pt"
    cfg_json = ckpt_dir / "config.json"

    if not overwrite and best_pt.is_file() and cfg_json.is_file():
        prev_cfg = json.loads(cfg_json.read_text(encoding="utf-8"))
        if prev_cfg.get("status") == "completed":
            LOGGER.info("Skipping completed run %s (found %s)", run_name, best_pt)
            return prev_cfg

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if num_workers is None:
        num_workers = default_num_workers()

    df = pd.read_csv(cache_manifest)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    include_residual = (arch.upper() == "C" and fusion == "resid")
    train_ds = PairDataset(
        train_df,
        transform=PairedTransform(is_train=True, seed=seed),
        include_residual=include_residual,
    )
    val_ds = PairDataset(
        val_df,
        transform=PairedTransform(is_train=False),
        include_residual=include_residual,
    )
    sampler = GroupBalancedSampler(train_ds.group_vals, seed=seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    val_nw = min(2, num_workers)
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_nw,
        pin_memory=True,
        persistent_workers=False,
    )

    model = build_v2_model(
        arch=arch,
        fusion=fusion,
        backbone=backbone,
        pretrained=pretrained,
        share_encoder=share_encoder,
        use_aux_heads=use_aux_heads,
        stream_dropout=stream_dropout,
    ).to(device=device, memory_format=torch.channels_last)

    ema = ModelEMA(model, decay=0.995)
    param_counts = count_parameters(model)

    optimizer = torch.optim.AdamW(
        make_param_groups(model, backbone_lr=backbone_lr, head_lr=head_lr),
        weight_decay=weight_decay,
    )

    steps_per_epoch = max(1, len(train_loader))
    warmup_steps = steps_per_epoch  # 1 epoch linear warmup
    total_steps = max(warmup_steps + 1, epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(0.05, float(step + 1) / float(warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(1e-3, 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, progress)))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc = -1.0
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    best_state: dict[str, torch.Tensor] | None = None
    wait = 0
    history: list[dict[str, Any]] = []
    t_run0 = time.time()

    LOGGER.info(
        "[%s] Starting training: arch=%s fusion=%s seed=%d epochs=%d patience=%d bs=%d workers=%d train=%d val=%d params=%s",
        run_name, arch, fusion, seed, epochs, patience, batch_size, num_workers,
        len(train_df), len(val_df), f"{param_counts['total_params']:,}",
    )

    for epoch in range(1, epochs + 1):
        t_ep0 = time.time()
        sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        n_seen = 0

        for batch in train_loader:
            d = batch["d"].to(device, memory_format=torch.channels_last, non_blocking=True)
            e = batch["e"].to(device, memory_format=torch.channels_last, non_blocking=True)
            r = batch["r"].to(device, memory_format=torch.channels_last, non_blocking=True) if "r" in batch else None
            y = batch["y"].to(device, non_blocking=True)
            class3 = batch["class3"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(d, e, r)
                loss = compute_v2_loss(out, y, class3)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

            bs = y.size(0)
            running_loss += float(loss.item()) * bs
            n_seen += bs

        train_loss = running_loss / max(1, n_seen)
        val_m = evaluate_validation(ema.ema, val_loader, val_df, device)
        ep_sec = time.time() - t_ep0
        cur_lr = optimizer.param_groups[0]["lr"]

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "lr_backbone": round(cur_lr, 8),
            "epoch_sec": round(ep_sec, 2),
            **val_m,
        }
        history.append(rec)
        LOGGER.info(
            "[%s] Ep %02d/%02d | loss=%.4f | val_vid_AUC=%.4f | val_crop_AUC=%.4f | "
            "FPR_u0=%.4f | FPR_u1=%.4f (gap=%+.4f) | cls3_acc=%.4f | %.1fs",
            run_name, epoch, epochs, train_loss,
            val_m["val_video_auc"], val_m["val_crop_auc"],
            val_m["val_fpr_real_u0_05"], val_m["val_fpr_real_u1_05"], val_m["val_enh_gap_05"],
            val_m["val_video_cls3_acc"], ep_sec,
        )

        if val_m["val_video_auc"] > best_auc + 1e-4:
            best_auc = val_m["val_video_auc"]
            best_epoch = epoch
            best_metrics = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in ema.ema.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                LOGGER.info("[%s] Early stopping at epoch %d (best epoch=%d, val_vid_AUC=%.4f)",
                            run_name, epoch, best_epoch, best_auc)
                break

    total_sec = time.time() - t_run0
    assert best_state is not None

    run_config = {
        "status": "completed",
        "run_name": run_name,
        "arch": arch,
        "fusion": fusion,
        "backbone": backbone,
        "seed": seed,
        "epochs_max": epochs,
        "patience": patience,
        "batch_size": batch_size,
        "backbone_lr": backbone_lr,
        "head_lr": head_lr,
        "weight_decay": weight_decay,
        "label_smoothing": 0.05,
        "cls3_weight": 0.3,
        "aux_stream_weight": 0.3 if (arch.upper() == "C" and fusion != "early" and use_aux_heads) else 0.0,
        "share_encoder": share_encoder,
        "use_aux_heads": use_aux_heads,
        "stream_dropout": stream_dropout,
        "include_residual": include_residual,
        "ema": True,
        "grad_clip": 1.0,
        "channels_last": True,
        "cache_manifest": cache_manifest.as_posix(),
        "cache_manifest_sha256": sha256_file(cache_manifest),
        "param_counts": param_counts,
        "best_epoch": best_epoch,
        "best_val_video_auc": best_auc,
        "best_val_metrics": best_metrics,
        "train_time_sec": round(total_sec, 2),
        "checkpoint": best_pt.as_posix(),
    }

    torch.save({"model_state_dict": best_state, "config": run_config}, best_pt)
    cfg_json.write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    del train_loader, val_loader, model, ema, optimizer, scaler, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return run_config


def select_best_c(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose best C fusion variant by highest val video AUC and smallest |val enhancement gap|."""
    best = max(
        candidates,
        key=lambda c: (
            round(c["best_val_video_auc"], 4),
            -abs(c["best_val_metrics"]["val_enh_gap_05"]),
        ),
    )
    return {
        "chosen_fusion": best["fusion"],
        "chosen_run": best["run_name"],
        "candidates": [
            {
                "run_name": c["run_name"],
                "fusion": c["fusion"],
                "val_video_auc": c["best_val_video_auc"],
                "val_enh_gap_05": c["best_val_metrics"]["val_enh_gap_05"],
                "val_fpr_real_u0_05": c["best_val_metrics"]["val_fpr_real_u0_05"],
                "val_fpr_real_u1_05": c["best_val_metrics"]["val_fpr_real_u1_05"],
                "val_video_cls3_acc": c["best_val_metrics"]["val_video_cls3_acc"],
            }
            for c in candidates
        ],
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train v2 Models A, B, and C.")
    ap.add_argument("--cache-manifest", type=Path, default=None)
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--arch", choices=["A", "B", "C"], default="A")
    ap.add_argument("--fusion", choices=["late", "resid", "early"], default="late")
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--run-name", default=None, help="Optional explicit run directory name")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--share-encoder", action="store_true")
    ap.add_argument("--no-aux-heads", action="store_true")
    ap.add_argument("--stream-dropout", type=float, default=0.15)
    ap.add_argument("--run-all", action="store_true", help="Run screening + multi-seed training suite.")
    ap.add_argument("--speed-mode", action="store_true", help="Speed mode: C-late vs C-resid screen, A(3), C(3), B(1), 12 ep, patience 3.")
    ap.add_argument("--smoke", action="store_true", help="End-to-end 2-epoch smoke run for A, B, and C on smoke cache.")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    cache_manifest = args.cache_manifest or (
        Path("data/v2/smoke/cache/cache_manifest.csv") if args.smoke else Path("data/v2/cache/cache_manifest.csv")
    )
    out_root = args.out_root or (Path("runs/v2/smoke") if args.smoke else Path("runs/v2"))
    log_dir = out_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / ("train_smoke.log" if args.smoke else "train.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_file, mode="a"), logging.StreamHandler()],
    )

    if args.smoke:
        epochs = args.epochs or 2
        patience = args.patience or 2
        nw = 2 if args.num_workers is None else args.num_workers
        bs = min(args.batch_size, 16)
        smoke_runs = []
        for run_name, arch, fusion in [
            ("smoke_A_seed0", "A", "late"),
            ("smoke_B_seed0", "B", "late"),
            ("smoke_C_late_seed0", "C", "late"),
            ("smoke_C_resid_seed0", "C", "resid"),
        ]:
            smoke_runs.append(
                train_single_run(
                    run_name=run_name,
                    arch=arch,
                    fusion=fusion,
                    seed=0,
                    cache_manifest=cache_manifest,
                    out_root=out_root,
                    epochs=epochs,
                    patience=patience,
                    batch_size=bs,
                    num_workers=nw,
                    overwrite=True,
                )
            )
        (out_root / "smoke_train_summary.json").write_text(json.dumps(smoke_runs, indent=2), encoding="utf-8")
        LOGGER.info("Smoke training finished for A, B, C-late, C-resid.")
        return

    epochs = args.epochs or (12 if args.speed_mode else 20)
    patience = args.patience or (3 if args.speed_mode else 4)
    nw = args.num_workers if args.num_workers is not None else default_num_workers()

    if not args.run_all:
        if args.run_name:
            run_name = args.run_name
        else:
            suffix = f"_{args.fusion}" if args.arch == "C" else ""
            if args.backbone != "efficientnet_b0":
                suffix += f"_{args.backbone}"
            if args.share_encoder:
                suffix += "_shared"
            run_name = f"Model_{args.arch}{suffix}_seed{args.seed}"
        train_single_run(
            run_name=run_name,
            arch=args.arch,
            fusion=args.fusion,
            seed=args.seed,
            cache_manifest=cache_manifest,
            out_root=out_root,
            epochs=epochs,
            patience=patience,
            batch_size=args.batch_size,
            num_workers=nw,
            share_encoder=args.share_encoder,
            use_aux_heads=not args.no_aux_heads,
            stream_dropout=args.stream_dropout,
            backbone=args.backbone,
            overwrite=args.overwrite,
        )
        return

    # Full / Speed-mode suite
    runs_done: list[dict[str, Any]] = []

    # 1. Screen C variants on seed 0
    screen_fusions = ["late", "resid"] if args.speed_mode else ["late", "resid", "early"]
    c_candidates = []
    for fus in screen_fusions:
        cfg = train_single_run(
            run_name=f"Model_C_{fus}_seed0",
            arch="C",
            fusion=fus,
            seed=0,
            cache_manifest=cache_manifest,
            out_root=out_root,
            epochs=epochs,
            patience=patience,
            batch_size=args.batch_size,
            num_workers=nw,
            overwrite=args.overwrite,
        )
        c_candidates.append(cfg)
        runs_done.append(cfg)

    if not args.speed_mode:
        # Full mode C ablations on seed 0
        for ab_name, kw in [
            ("Model_C_late_noaux_seed0", dict(fusion="late", use_aux_heads=False)),
            ("Model_C_late_nodrop_seed0", dict(fusion="late", stream_dropout=0.0)),
            ("Model_C_late_shared_seed0", dict(fusion="late", share_encoder=True)),
        ]:
            runs_done.append(
                train_single_run(
                    run_name=ab_name,
                    arch="C",
                    seed=0,
                    cache_manifest=cache_manifest,
                    out_root=out_root,
                    epochs=epochs,
                    patience=patience,
                    batch_size=args.batch_size,
                    num_workers=nw,
                    overwrite=args.overwrite,
                    **kw,
                )
            )

    screening = select_best_c(c_candidates)
    (out_root / "screening_summary.json").write_text(json.dumps(screening, indent=2), encoding="utf-8")
    chosen_fusion = screening["chosen_fusion"]
    LOGGER.info("Screening selected Model C fusion='%s': %s", chosen_fusion, json.dumps(screening))

    # 2. Train A (seeds 0,1,2), B (seed 0 in speed-mode else 0,1,2), chosen C (seeds 1,2)
    for seed in (0, 1, 2):
        runs_done.append(
            train_single_run(
                run_name=f"Model_A_seed{seed}",
                arch="A",
                fusion="late",
                seed=seed,
                cache_manifest=cache_manifest,
                out_root=out_root,
                epochs=epochs,
                patience=patience,
                batch_size=args.batch_size,
                num_workers=nw,
                overwrite=args.overwrite,
            )
        )

    b_seeds = (0,) if args.speed_mode else (0, 1, 2)
    for seed in b_seeds:
        runs_done.append(
            train_single_run(
                run_name=f"Model_B_seed{seed}",
                arch="B",
                fusion="late",
                seed=seed,
                cache_manifest=cache_manifest,
                out_root=out_root,
                epochs=epochs,
                patience=patience,
                batch_size=args.batch_size,
                num_workers=nw,
                overwrite=args.overwrite,
            )
        )

    for seed in (1, 2):
        runs_done.append(
            train_single_run(
                run_name=f"Model_C_{chosen_fusion}_seed{seed}",
                arch="C",
                fusion=chosen_fusion,
                seed=seed,
                cache_manifest=cache_manifest,
                out_root=out_root,
                epochs=epochs,
                patience=patience,
                batch_size=args.batch_size,
                num_workers=nw,
                overwrite=args.overwrite,
            )
        )

    summary = {
        "speed_mode": args.speed_mode,
        "chosen_c_fusion": chosen_fusion,
        "screening": screening,
        "runs": runs_done,
    }
    (out_root / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Saved training summary to %s", out_root / "training_summary.json")


if __name__ == "__main__":
    main()
