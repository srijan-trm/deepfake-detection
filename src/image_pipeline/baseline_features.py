"""Module 2 – Extract frozen backbone features (.npy) and fit sklearn baseline.

Reads data/image/outputs/dataset.csv, extracts 1280-d embeddings with frozen
pretrained EfficientNet-B0 (timm) for both X (x_path) and enhance(X) (x_enh_path),
caches them to data/image/outputs/features/{feats_x.npy, feats_enh.npy}, and
fits LogisticRegression baselines for:
  - Model A: X only
  - Model B: enhance(X) only
  - Model C: [X, enhance(X)] concatenated

Reports 3-class accuracy, binary (FAKE vs not-FAKE) accuracy, F1, ROC-AUC, and
false-positive rate on ENHANCED-REAL (fraction of ENHANCED-REAL predicted FAKE)
on valid and test splits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    from .config import OUTPUT_ROOT, PROJECT_ROOT
except ImportError:
    from config import OUTPUT_ROOT, PROJECT_ROOT


SEED = 42
CLASSES = ["REAL", "ENHANCED-REAL", "FAKE"]


class ImagePathDataset(Dataset):
    def __init__(self, paths: list[str], transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(PROJECT_ROOT / self.paths[idx]).convert("RGB")
        return self.transform(img)


def extract_unique_features(
    unique_paths: list[str],
    backbone_name: str,
    batch_size: int,
) -> dict[str, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(backbone_name, pretrained=True, num_classes=0)
    model.eval().to(device)

    data_cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    ds = ImagePathDataset(unique_paths, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    chunks: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Extracting {backbone_name}", unit="batch"):
            batch = batch.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                feats = model(batch)
            chunks.append(feats.float().cpu().numpy())

    all_feats = np.concatenate(chunks, axis=0).astype(np.float32)
    return {p: all_feats[i] for i, p in enumerate(unique_paths)}


def evaluate_model(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    eval_splits: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict:
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=SEED),
    )
    clf.fit(X_train, y_train)

    classes = list(clf.classes_)
    fake_idx = classes.index("FAKE")

    metrics: dict[str, dict] = {}
    for split_name, (X_ev, y_ev) in eval_splits.items():
        preds = clf.predict(X_ev)
        probs = clf.predict_proba(X_ev)

        acc_3cls = float(accuracy_score(y_ev, preds))

        # Binary: FAKE vs not-FAKE (REAL + ENHANCED-REAL)
        y_bin = (y_ev == "FAKE").astype(int)
        pred_bin = (preds == "FAKE").astype(int)
        fake_prob = probs[:, fake_idx]

        acc_bin = float(accuracy_score(y_bin, pred_bin))
        f1_bin = float(f1_score(y_bin, pred_bin))
        auc_bin = float(roc_auc_score(y_bin, fake_prob))

        enh_real_mask = y_ev == "ENHANCED-REAL"
        fpr_enh_real = float((preds[enh_real_mask] == "FAKE").mean())

        real_mask = y_ev == "REAL"
        fpr_real = float((preds[real_mask] == "FAKE").mean())

        metrics[split_name] = {
            "acc_3class": round(acc_3cls, 4),
            "acc_binary": round(acc_bin, 4),
            "f1_binary": round(f1_bin, 4),
            "roc_auc_binary": round(auc_bin, 4),
            "fpr_enhanced_real": round(fpr_enh_real, 4),
            "fpr_real": round(fpr_real, 4),
        }
        print(
            f"[{name} | {split_name:5s}] "
            f"3-cls acc={acc_3cls:.4f} | bin acc={acc_bin:.4f} | "
            f"F1={f1_bin:.4f} | AUC={auc_bin:.4f} | "
            f"FPR(ENHANCED-REAL)={fpr_enh_real:.4f} | FPR(REAL)={fpr_real:.4f}"
        )
    return metrics


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Extract frozen features and fit sklearn baseline.")
    ap.add_argument("--dataset", type=Path, default=OUTPUT_ROOT / "dataset.csv")
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--recompute", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.dataset, dtype={"image_id": str})

    feat_dir = OUTPUT_ROOT / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    x_npy = feat_dir / "feats_x.npy"
    enh_npy = feat_dir / "feats_enh.npy"

    if not args.recompute and x_npy.exists() and enh_npy.exists():
        feats_x = np.load(x_npy)
        feats_enh = np.load(enh_npy)
        if len(feats_x) == len(df) and len(feats_enh) == len(df):
            print(f"Loaded cached features: {x_npy.name} {feats_x.shape}, {enh_npy.name} {feats_enh.shape}")
        else:
            args.recompute = True

    if args.recompute or not (x_npy.exists() and enh_npy.exists()):
        unique_paths = sorted(set(df["x_path"]).union(set(df["x_enh_path"])))
        print(f"Extracting {args.backbone} features for {len(unique_paths)} unique images...")
        feat_map = extract_unique_features(unique_paths, args.backbone, args.batch_size)
        feats_x = np.stack([feat_map[p] for p in df["x_path"]]).astype(np.float32)
        feats_enh = np.stack([feat_map[p] for p in df["x_enh_path"]]).astype(np.float32)
        np.save(x_npy, feats_x)
        np.save(enh_npy, feats_enh)
        print(f"Saved {x_npy.relative_to(PROJECT_ROOT)} {feats_x.shape} and {enh_npy.relative_to(PROJECT_ROOT)} {feats_enh.shape}")

    train_m = (df["split"] == "train").to_numpy()
    valid_m = (df["split"] == "valid").to_numpy()
    test_m = (df["split"] == "test").to_numpy()
    y = df["label"].to_numpy()

    feats_both = np.hstack([feats_x, feats_enh])

    results = {}
    for variant, mat in [("Model_A_X", feats_x), ("Model_B_enhX", feats_enh), ("Model_C_both", feats_both)]:
        results[variant] = evaluate_model(
            variant,
            mat[train_m],
            y[train_m],
            {"valid": (mat[valid_m], y[valid_m]), "test": (mat[test_m], y[test_m])},
        )

    metrics_path = OUTPUT_ROOT / "baseline_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved metrics to {metrics_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
