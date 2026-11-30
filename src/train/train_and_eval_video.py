"""Train and evaluate video Models A, B, and C across seeds [0, 1, 2].

Reads data/enhanced/dataset.csv (verifying splits match manifest.csv).
Trains Models A (X), B (enhance(X)), and C (X + enhance(X)) with efficientnet_b0
(only blocks[-1], conv_head, bn2, and MLP head unfrozen; fp16; batch_size=16;
backbone_lr=3e-5, head_lr=3e-4; early stopping on val_loss).

By default (normal runs), loads ONLY train and val, evaluates ONLY on val, and
writes validation metrics (results/video_val_metrics.json) and validation
predictions (results/video_val_predictions.csv).

Only when --final is passed is the test split loaded and evaluated, writing
results/video_metrics.json and appending a dated config entry to
results/test_runs.log. The test split is never used for early stopping,
threshold calibration, aggregation choice, or model selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.image_pipeline.ablation_and_gradcam import derangement_indices, eval_c_from_features, extract_c_stream_features
from src.image_pipeline.eval_baseline_ci import CLASSES, N_BOOT, compute_metrics
from src.image_pipeline.finetune import DeepfakeClassifier, PairDataset, predict_loader, set_seed
from src.image_pipeline.robustness import (
    BACKBONE_LR,
    BATCH_SIZE,
    EPOCHS,
    HEAD_LR,
    PATIENCE,
    SEEDS,
    mean_sd,
)


FAKE_IDX = CLASSES.index("FAKE")
BACKBONE_NAME = "efficientnet_b0"
PREPROCESSING_SETTINGS = {
    "face_crop": {
        "detector": "retinaface_resnet50",
        "conf": 0.9,
        "num_frames": 8,
        "size": 224,
        "margin": 0.25,
        "quality": 90,
    },
    "degradation": {
        "blur_ksize": [3, 3],
        "blur_sigma": 0.75,
        "scale_factor": 0.75,
        "jpeg_quality": 65,
    },
    "gfpgan": {
        "model": "GFPGANv1.4",
        "arch": "clean",
        "channel_multiplier": 2,
        "upscale": 1,
        "bg_upsampler": None,
        "has_aligned": False,
        "paste_back": True,
        "weight": 0.3,
    },
}


class ModelC_V3(nn.Module):
    """Model C with stream dropout (p=0.3), auxiliary per-stream heads, and [f_X, f_enh, |f_X - f_enh|] fusion."""

    def __init__(
        self,
        backbone_name: str = BACKBONE_NAME,
        head_hidden: int = 256,
        dropout: float = 0.3,
        stream_dropout: float = 0.3,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.stream_dropout = stream_dropout
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
        for p in self.backbone.parameters():
            p.requires_grad = False
        for mod in (self.backbone.blocks[-1], self.backbone.conv_head, self.backbone.bn2):
            for p in mod.parameters():
                p.requires_grad = True

        nf = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(nf * 3, head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )
        self.aux_head_x = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(nf, head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )
        self.aux_head_enh = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(nf, head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )

    def forward_with_aux(self, x: torch.Tensor, x_enh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fx = self.backbone(x)
        fe = self.backbone(x_enh)
        aux_x = self.aux_head_x(fx)
        aux_e = self.aux_head_enh(fe)

        fx_fuse, fe_fuse = fx, fe
        if self.training and self.stream_dropout > 0:
            bsz = fx.size(0)
            r = torch.rand(bsz, device=fx.device)
            drop_x = (r < self.stream_dropout * 0.5).unsqueeze(1)
            drop_e = ((r >= self.stream_dropout * 0.5) & (r < self.stream_dropout)).unsqueeze(1)
            fx_fuse = fx_fuse.masked_fill(drop_x, 0.0)
            fe_fuse = fe_fuse.masked_fill(drop_e, 0.0)

        fused = torch.cat([fx_fuse, fe_fuse, torch.abs(fx_fuse - fe_fuse)], dim=1)
        return self.head(fused), aux_x, aux_e

    def forward(self, x: torch.Tensor, x_enh: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_aux(x, x_enh)
        return logits


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model(train_variant: str, arch_variant: str) -> tuple[nn.Module, bool]:
    """Return (model, is_binary) for the requested training variant and architecture."""
    is_binary = train_variant == "v1"
    if train_variant == "v3":
        if arch_variant != "C":
            raise ValueError("v3 is only defined for Model C")
        return ModelC_V3(stream_dropout=0.3, num_classes=3), False
    return DeepfakeClassifier(variant=arch_variant, num_classes=(1 if is_binary else 3)), is_binary


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device, is_binary: bool) -> np.ndarray:
    """Predict probabilities of shape (N, 3) where [:, FAKE_IDX] is P(FAKE)."""
    model.eval()
    all_probs = []
    use_amp = device.type == "cuda"
    for x, x_enh, _ in loader:
        x = x.to(device, non_blocking=True)
        x_enh = x_enh.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x, x_enh)
        if is_binary:
            p_fake = torch.sigmoid(logits.float().squeeze(1)).cpu().numpy()
            probs = np.stack([1.0 - p_fake, np.zeros_like(p_fake), p_fake], axis=1)
        else:
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        all_probs.append(probs)
    return np.concatenate(all_probs, axis=0)


def unique_ckpt_paths(ckpt_dir: Path, stem: str) -> tuple[Path, Path]:
    """Return non-overwriting (.pt, .json) paths, appending a UTC timestamp if either exists."""
    pt_path = ckpt_dir / f"{stem}.pt"
    json_path = ckpt_dir / f"{stem}.json"
    if pt_path.exists() or json_path.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        pt_path = ckpt_dir / f"{stem}_{ts}.pt"
        json_path = ckpt_dir / f"{stem}_{ts}.json"
    return pt_path, json_path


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


def train_one_seed_val_auc(
    arch_variant: str,
    seed: int,
    loaders: dict[str, DataLoader],
    val_y_bin: np.ndarray,
    device: torch.device,
    eval_test: bool = False,
    train_variant: str = "baseline",
    epochs: int = EPOCHS,
) -> tuple[nn.Module, dict[str, torch.Tensor], np.ndarray, np.ndarray | None, float, int, float]:
    """Train one seed with early stopping on validation binary ROC-AUC."""
    t0 = time.time()
    set_seed(seed)
    model, is_binary = build_model(train_variant, arch_variant)
    model = model.to(device)

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": BACKBONE_LR},
            {"params": head_params, "lr": HEAD_LR},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion: nn.Module = nn.BCEWithLogitsLoss() if is_binary else nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_auc = -1.0
    best_epoch = 0
    best_state = None
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for x, x_enh, y in loaders["train"]:
            x = x.to(device, non_blocking=True)
            x_enh = x_enh.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if train_variant == "v3":
                    logits, aux_x, aux_e = model.forward_with_aux(x, x_enh)
                    loss = criterion(logits, y) + 0.3 * 0.5 * (criterion(aux_x, y) + criterion(aux_e, y))
                else:
                    logits = model(x, x_enh)
                    if is_binary:
                        loss = criterion(logits.squeeze(1), (y == FAKE_IDX).float())
                    else:
                        loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        ep_val_probs = predict_probs(model, loaders["valid"], device, is_binary=is_binary)
        val_auc = float(roc_auc_score(val_y_bin, ep_val_probs[:, FAKE_IDX]))
        if val_auc > best_val_auc + 1e-4:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_probs = predict_probs(model, loaders["valid"], device, is_binary=is_binary)
    test_probs = None
    if eval_test:
        test_probs = predict_probs(model, loaders["test"], device, is_binary=is_binary)
    elapsed = time.time() - t0
    return model, best_state, val_probs, test_probs, elapsed, best_epoch, best_val_auc


def cluster_bootstrap_by_video(
    videos: np.ndarray,
    y_true: np.ndarray,
    preds: np.ndarray,
    fake_prob: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = 42,
    x_version: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """Cluster bootstrap resampling unique video IDs with replacement."""
    rng = np.random.default_rng(seed)
    unique_vids = np.unique(videos)
    vid_to_idx = {v: np.where(videos == v)[0] for v in unique_vids}

    accs, aucs, fpr_r, fpr_er = [], [], [], []
    fake_deg_rec, fake_enh_rec = [], []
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
        rm = yt == "REAL"
        if rm.any():
            fpr_r.append(float((pr[rm] == "FAKE").mean()))
        em = yt == "ENHANCED-REAL"
        if em.any():
            fpr_er.append(float((pr[em] == "FAKE").mean()))
        if x_version is not None:
            xv = x_version[idx]
            dm = (yt == "FAKE") & (xv == "deg")
            if dm.any():
                fake_deg_rec.append(float((pr[dm] == "FAKE").mean()))
            ehm = (yt == "FAKE") & (xv == "enh")
            if ehm.any():
                fake_enh_rec.append(float((pr[ehm] == "FAKE").mean()))

    out = {
        "acc_binary": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
        "roc_auc_binary": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "fpr_real": [round(float(np.percentile(fpr_r, 2.5)), 4), round(float(np.percentile(fpr_r, 97.5)), 4)],
        "fpr_enhanced_real": [round(float(np.percentile(fpr_er, 2.5)), 4), round(float(np.percentile(fpr_er, 97.5)), 4)],
    }
    if fake_deg_rec:
        out["fake_deg_recall"] = [round(float(np.percentile(fake_deg_rec, 2.5)), 4), round(float(np.percentile(fake_deg_rec, 97.5)), 4)]
    if fake_enh_rec:
        out["fake_enh_recall"] = [round(float(np.percentile(fake_enh_rec, 2.5)), 4), round(float(np.percentile(fake_enh_rec, 97.5)), 4)]
    return out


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


def run_pixel_diff_baseline(
    split_dfs: dict[str, pd.DataFrame],
    subsets: dict[str, np.ndarray],
    eval_split: str,
) -> dict:
    """Single-feature LogisticRegression on MAD(X, enhance(X)) predicting FAKE vs not-FAKE."""
    mad_by_split = {
        sp: np.array([compute_mad(r.x_path, r.x_enh_path) for r in sdf.itertuples(index=False)], dtype=np.float32)[:, None]
        for sp, sdf in split_dfs.items()
    }
    y_train_bin = (split_dfs["train"]["label"] == "FAKE").astype(int).to_numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    clf.fit(mad_by_split["train"], y_train_bin)

    eval_df = split_dfs[eval_split]
    eval_probs_bin = clf.predict_proba(mad_by_split[eval_split])[:, 1]
    eval_preds = np.where(eval_probs_bin >= 0.5, "FAKE", "REAL")

    out: dict = {}
    for sub_name, mask in subsets.items():
        sub_df = eval_df[mask].reset_index(drop=True)
        sub_y = sub_df["label"].to_numpy()
        sub_preds = eval_preds[mask]
        sub_prob = eval_probs_bin[mask]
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


def save_checkpoint_and_sidecar(
    train_variant: str,
    model_name: str,
    arch_variant: str,
    seed: int,
    best_state: dict[str, torch.Tensor],
    data_cfg: dict,
    best_epoch: int,
    best_val_auc: float,
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    manifest_hash: str,
    epochs: int,
) -> tuple[Path, Path]:
    """Save best-validation checkpoint (.pt) and JSON sidecar (.json) without overwriting."""
    ckpt_dir = Path("results/checkpoints") / train_variant
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pt_path, json_path = unique_ckpt_paths(ckpt_dir, f"{model_name}_seed{seed}")

    val_y = val_df["label"].to_numpy()
    val_y_bin = (val_y == "FAKE").astype(int)
    crop_auc = float(roc_auc_score(val_y_bin, val_probs[:, FAKE_IDX]))
    crop_tau = float(np.quantile(val_probs[val_y != "FAKE", FAKE_IDX], 0.90))
    crop_cal_rec = float((val_probs[val_y == "FAKE", FAKE_IDX] >= crop_tau).mean())

    v_y, _, v_probs, _ = aggregate_video_probs(val_df, val_probs)
    v_y_bin = (v_y == "FAKE").astype(int)
    vid_auc = float(roc_auc_score(v_y_bin, v_probs[:, FAKE_IDX]))
    vid_tau = float(np.quantile(v_probs[v_y != "FAKE", FAKE_IDX], 0.90))
    vid_cal_rec = float((v_probs[v_y == "FAKE", FAKE_IDX] >= vid_tau).mean())

    meta = {
        "config": {
            "train_variant": train_variant,
            "arch_variant": arch_variant,
            "model_name": model_name,
            "seed": seed,
            "batch_size": BATCH_SIZE,
            "epochs": epochs,
            "patience": PATIENCE,
            "backbone_lr": BACKBONE_LR,
            "head_lr": HEAD_LR,
            "weight_decay": 1e-4,
            "early_stop_metric": "val_roc_auc_binary",
        },
        "backbone_name": BACKBONE_NAME,
        "input_size": list(data_cfg["input_size"]),
        "normalisation": {
            "mean": [float(x) for x in data_cfg["mean"]],
            "std": [float(x) for x in data_cfg["std"]],
            "interpolation": str(data_cfg["interpolation"]),
            "crop_pct": float(data_cfg["crop_pct"]),
        },
        "best_epoch": int(best_epoch),
        "best_val_auc": round(float(best_val_auc), 6),
        "calibrated_thresholds": {
            "crop_tau_10pct": round(crop_tau, 6),
            "video_tau_10pct": round(vid_tau, 6),
        },
        "val_metrics": {
            "crop_auc": round(crop_auc, 6),
            "video_auc": round(vid_auc, 6),
            "crop_cal_fake_recall": round(crop_cal_rec, 6),
            "video_cal_fake_recall": round(vid_cal_rec, 6),
        },
        "aggregation_rule": "mean",
        "manifest_sha256": manifest_hash,
    }

    torch.save({"model_state_dict": best_state, **meta}, pt_path)
    sidecar = {**meta, "preprocessing": PREPROCESSING_SETTINGS}
    json_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return pt_path, json_path


def run_eval_only(ckpt_path: Path, eval_final: bool, device: torch.device) -> None:
    """Load a saved checkpoint and reproduce its validation metrics (or test only if --final)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    train_variant = cfg["train_variant"]
    arch_variant = cfg["arch_variant"]

    df = pd.read_csv("data/enhanced/dataset.csv")
    man = pd.read_csv("manifest.csv").set_index("path")["split"].to_dict()
    assert (df["video"].map(man) == df["split"]).all(), "dataset.csv splits do not match manifest.csv"

    eval_split = "test" if eval_final else "val"
    eval_df = df[df["split"] == eval_split].reset_index(drop=True)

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
        PairDataset(eval_df, transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    model, is_binary = build_model(train_variant, arch_variant)
    model.load_state_dict({k: v.to(device) for k, v in ckpt["model_state_dict"].items()})
    model = model.to(device)
    probs = predict_probs(model, loader, device, is_binary=is_binary)

    y_arr = eval_df["label"].to_numpy()
    y_bin = (y_arr == "FAKE").astype(int)
    crop_auc = float(roc_auc_score(y_bin, probs[:, FAKE_IDX]))
    crop_tau = float(ckpt["calibrated_thresholds"]["crop_tau_10pct"])
    crop_cal_rec = float((probs[y_arr == "FAKE", FAKE_IDX] >= crop_tau).mean())

    v_y, _, v_probs, _ = aggregate_video_probs(eval_df, probs)
    v_y_bin = (v_y == "FAKE").astype(int)
    vid_auc = float(roc_auc_score(v_y_bin, v_probs[:, FAKE_IDX]))
    vid_tau = float(ckpt["calibrated_thresholds"]["video_tau_10pct"])
    vid_cal_rec = float((v_probs[v_y == "FAKE", FAKE_IDX] >= vid_tau).mean())

    print(f"Loaded checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Eval split: {eval_split} | Variant: {train_variant}_{arch_variant} | Seed: {cfg['seed']} | Best epoch: {ckpt['best_epoch']}")

    if not eval_final:
        saved = ckpt["val_metrics"]
        repro = {
            "crop_auc": round(crop_auc, 6),
            "video_auc": round(vid_auc, 6),
            "crop_cal_fake_recall": round(crop_cal_rec, 6),
            "video_cal_fake_recall": round(vid_cal_rec, 6),
        }
        matches = all(abs(repro[k] - saved[k]) <= 1e-4 for k in saved)
        print(f"Saved val metrics     : {saved}")
        print(f"Reproduced val metrics: {repro}")
        print(f"Metrics match (tol=1e-4): {'MATCH' if matches else 'MISMATCH'}")
    else:
        print(
            f"Test metrics: crop_auc={crop_auc:.6f}, video_auc={vid_auc:.6f}, "
            f"crop_cal_rec={crop_cal_rec:.6f}, video_cal_rec={vid_cal_rec:.6f}"
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train and evaluate video Models A, B, and C.")
    ap.add_argument(
        "--final",
        action="store_true",
        help="Evaluate on the held-out test split (writes results/video_metrics.json and logs to results/test_runs.log).",
    )
    ap.add_argument("--eval-only", type=Path, default=None, help="Load checkpoint (.pt) and reproduce metrics.")
    ap.add_argument("--variant", choices=["baseline", "v1", "v3"], default="baseline")
    ap.add_argument("--models", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.eval_only is not None:
        run_eval_only(args.eval_only, eval_final=args.final, device=device)
        return

    eval_split = "test" if args.final else "val"
    splits_to_load = ("train", "val", "test") if args.final else ("train", "val")

    df = pd.read_csv("data/enhanced/dataset.csv")
    man = pd.read_csv("manifest.csv").set_index("path")["split"].to_dict()
    assert (df["video"].map(man) == df["split"]).all(), "dataset.csv splits do not match manifest.csv"
    df = df[df["split"].isin(splits_to_load)].reset_index(drop=True)
    manifest_hash = sha256_file(Path("manifest.csv"))

    tmp_backbone = timm.create_model(BACKBONE_NAME, pretrained=False, num_classes=0)
    data_cfg = timm.data.resolve_model_data_config(tmp_backbone)
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    split_dfs = {sp: df[df["split"] == sp].reset_index(drop=True) for sp in splits_to_load}
    loaders = {
        sp: DataLoader(
            PairDataset(split_dfs[sp], transform),
            batch_size=BATCH_SIZE,
            shuffle=(sp == "train"),
            num_workers=4,
            pin_memory=True,
        )
        for sp in splits_to_load
    }
    train_loaders = {
        "train": loaders["train"],
        "valid": loaders["val"],
        "test": loaders["test"] if args.final else loaders["val"],
    }

    eval_df = split_dfs[eval_split]
    val_df = split_dfs["val"]
    keep_mask = (~eval_df["low_id"]).to_numpy()
    subsets = {"all": np.ones(len(eval_df), dtype=bool), "excl_low_id": keep_mask}

    results: dict = {
        "train_variant": args.variant,
        "eval_split": eval_split,
        "seeds": args.seeds,
        f"n_{eval_split}_all": int(len(eval_df)),
        f"n_{eval_split}_excl_low_id": int(keep_mask.sum()),
        "pixel_diff_baseline": run_pixel_diff_baseline(split_dfs, subsets, eval_split=eval_split),
        "models": {},
        "model_c_ablation": {},
    }

    val_pred_df = eval_df[["crop_id", "video", "pair_id", "frame_idx", "split", "label", "x_version", "low_id"]].copy()

    ablation_cases = ["full", "blank_X_zero", "blank_enhX_zero", "swap_X_rand", "swap_enhX_rand"]
    c_ablation: dict[str, dict[str, list[dict[str, float]]]] = {
        sub: {c: [] for c in ablation_cases} for sub in subsets
    }

    val_y_bin = (val_df["label"] == "FAKE").astype(int).to_numpy()
    arch_names = {"A": "Model_A_X", "B": "Model_B_enhX", "C": "Model_C_both"}
    selected_models = [(m, arch_names[m]) for m in args.models]

    for variant, model_name in selected_models:
        per_seed = []
        eval_probs_seeds = []

        for seed in args.seeds:
            print(f"[{args.variant}:{model_name}] Training seed={seed} (early stop on val AUC, epochs={args.epochs})...")
            model, best_state, val_probs, test_probs, train_time, best_epoch, best_val_auc = train_one_seed_val_auc(
                variant,
                seed,
                train_loaders,
                val_y_bin,
                device,
                eval_test=args.final,
                train_variant=args.variant,
                epochs=args.epochs,
            )
            pt_path, json_path = save_checkpoint_and_sidecar(
                train_variant=args.variant,
                model_name=model_name,
                arch_variant=variant,
                seed=seed,
                best_state=best_state,
                data_cfg=data_cfg,
                best_epoch=best_epoch,
                best_val_auc=best_val_auc,
                val_df=val_df,
                val_probs=val_probs,
                manifest_hash=manifest_hash,
                epochs=args.epochs,
            )
            print(
                f"[{args.variant}:{model_name}] seed={seed} done in {train_time:.2f}s | "
                f"best_epoch={best_epoch} | best_val_auc={best_val_auc:.4f} | "
                f"ckpt={pt_path} ({pt_path.stat().st_size / (1024 * 1024):.2f} MB)"
            )
            eval_probs = test_probs if args.final else val_probs
            assert eval_probs is not None
            eval_probs_seeds.append(eval_probs)

            for i, cls_name in enumerate(CLASSES):
                val_pred_df[f"{model_name}_seed{seed}_p_{cls_name}"] = np.round(eval_probs[:, i], 6)
            val_pred_df[f"{model_name}_seed{seed}_pred"] = [CLASSES[i] for i in eval_probs.argmax(axis=1)]

            seed_rec: dict = {
                "seed": seed,
                "train_time_sec": round(train_time, 2),
                "best_epoch": best_epoch,
                "best_val_auc": round(best_val_auc, 4),
                "checkpoint": pt_path.as_posix(),
                "sidecar": json_path.as_posix(),
            }
            v_val_y, _, v_val_probs, _ = aggregate_video_probs(val_df, val_probs)

            for sub_name, mask in subsets.items():
                sub_df = eval_df[mask].reset_index(drop=True)
                sub_probs = eval_probs[mask]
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

            if variant == "C" and args.variant == "baseline":
                fx, fe = extract_c_stream_features(model, loaders[eval_split], device)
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
                    sub_y = eval_df.loc[mask, "label"].to_numpy()
                    m_t = torch.from_numpy(mask)
                    for c_name, (vx, ve) in ab_inputs.items():
                        c_ablation[sub_name][c_name].append(
                            eval_c_from_features(model, vx[m_t], ve[m_t], sub_y, tau_c, device)
                        )

        mean_eval_probs = np.mean(eval_probs_seeds, axis=0)
        for i, cls_name in enumerate(CLASSES):
            val_pred_df[f"{model_name}_p_{cls_name}"] = np.round(mean_eval_probs[:, i], 6)
        val_pred_df[f"{model_name}_pred"] = [CLASSES[i] for i in mean_eval_probs.argmax(axis=1)]

        summary: dict = {}
        cluster_ci: dict = {}

        for sub_name, mask in subsets.items():
            sub_df = eval_df[mask].reset_index(drop=True)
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

            ens_crop_probs = mean_eval_probs[mask]
            ens_crop_preds = np.array([CLASSES[i] for i in ens_crop_probs.argmax(axis=1)])
            v_y, v_preds, v_probs, v_vids = aggregate_video_probs(sub_df, ens_crop_probs)

            cluster_ci[sub_name] = {
                "crop": cluster_bootstrap_by_video(
                    sub_vids,
                    sub_y,
                    ens_crop_preds,
                    ens_crop_probs[:, FAKE_IDX],
                    x_version=sub_df["x_version"].to_numpy(),
                ),
                "video": cluster_bootstrap_by_video(v_vids, v_y, v_preds, v_probs[:, FAKE_IDX]),
            }

        results["models"][model_name] = {
            "per_seed": per_seed,
            "summary": summary,
            "cluster_bootstrap_ci": cluster_ci,
        }

    if c_ablation["all"]["full"]:
        for sub_name in subsets:
            results["model_c_ablation"][sub_name] = {}
            for c_name in ablation_cases:
                runs = c_ablation[sub_name][c_name]
                results["model_c_ablation"][sub_name][c_name] = {
                    m: mean_sd([r[m] for r in runs])
                    for m in ("fpr_real", "fpr_enhanced_real", "roc_auc_binary", "cal_fake_recall")
                }

    Path("results").mkdir(parents=True, exist_ok=True)
    if args.final:
        out_path = Path("results/video_metrics.json")
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        log_entry = {
            "date": datetime.now(timezone.utc).isoformat(),
            "config": {
                "dataset": "data/enhanced/dataset.csv",
                "manifest": "manifest.csv",
                "train_variant": args.variant,
                "models": args.models,
                "seeds": args.seeds,
                "batch_size": BATCH_SIZE,
                "epochs": args.epochs,
                "patience": PATIENCE,
                "backbone_lr": BACKBONE_LR,
                "head_lr": HEAD_LR,
                "n_train": int(len(split_dfs["train"])),
                "n_val": int(len(split_dfs["val"])),
                "n_test": int(len(split_dfs["test"])),
                "out_path": out_path.as_posix(),
            },
        }
        log_path = Path("results/test_runs.log")
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(log_entry) + "\n")
        print(f"Logged --final test run to {log_path}")
    else:
        suffix = "" if (args.variant == "baseline" and args.models == ["A", "B", "C"] and args.epochs == EPOCHS) else f"_{args.variant}"
        if args.epochs < EPOCHS:
            suffix += f"_ep{args.epochs}"
        out_path = Path(f"results/video_val_metrics{suffix}.json")
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        pred_path = Path(f"results/video_val_predictions{suffix}.csv")
        val_pred_df.to_csv(pred_path, index=False)
        print(f"Saved validation predictions to {pred_path}")

    for sub_name in ("all", "excl_low_id"):
        print(f"\n==================== {eval_split.upper()} ({sub_name}) ====================")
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

        if results["model_c_ablation"]:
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
