"""Module 3 – End-to-end fine-tuning of Models A, B, and C.

Unfreezes only the last block of pretrained EfficientNet-B0 (blocks[-1], conv_head, bn2),
trains with fp16 autocast, batch_size <= 16, fixed seed=42, and early stopping on
validation loss. Saves the best checkpoint for each model, evaluates on test with
bootstrap 95% CIs (1000 resamples) and paired bootstrap diffs (C - A, C - B), and
writes data/image/outputs/finetune_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset

try:
    from .config import OUTPUT_ROOT, PROJECT_ROOT
    from .eval_baseline_ci import CLASSES, N_BOOT, SEED, bootstrap_ci, compute_metrics
except ImportError:
    from config import OUTPUT_ROOT, PROJECT_ROOT
    from eval_baseline_ci import CLASSES, N_BOOT, SEED, bootstrap_ci, compute_metrics


LABEL_TO_IDX = {lbl: i for i, lbl in enumerate(CLASSES)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PairDataset(Dataset):
    """Dataset returning (img_x, img_enh, label_idx) for Models A, B, and C."""

    def __init__(self, df: pd.DataFrame, transform) -> None:
        self.x_paths = df["x_path"].tolist()
        self.enh_paths = df["x_enh_path"].tolist()
        self.labels = [LABEL_TO_IDX[lbl] for lbl in df["label"].tolist()]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        img_x = self.transform(Image.open(PROJECT_ROOT / self.x_paths[idx]).convert("RGB"))
        img_enh = self.transform(Image.open(PROJECT_ROOT / self.enh_paths[idx]).convert("RGB"))
        return img_x, img_enh, self.labels[idx]


class DeepfakeClassifier(nn.Module):
    """Frozen-prefix EfficientNet-B0 with last block unfrozen + MLP head."""

    def __init__(
        self,
        variant: str,
        backbone_name: str = "efficientnet_b0",
        head_hidden: int = 256,
        dropout: float = 0.3,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)

        # Freeze entire backbone, then unfreeze only the last block + final conv/bn
        for p in self.backbone.parameters():
            p.requires_grad = False
        for mod in (self.backbone.blocks[-1], self.backbone.conv_head, self.backbone.bn2):
            for p in mod.parameters():
                p.requires_grad = True

        in_dim = self.backbone.num_features * (2 if variant == "C" else 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor, x_enh: torch.Tensor) -> torch.Tensor:
        if self.variant == "A":
            feat = self.backbone(x)
        elif self.variant == "B":
            feat = self.backbone(x_enh)
        else:
            feat = torch.cat([self.backbone(x), self.backbone(x_enh)], dim=1)
        return self.head(feat)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_probs = []
    use_amp = device.type == "cuda"

    for x, x_enh, y in loader:
        x = x.to(device, non_blocking=True)
        x_enh = x_enh.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x, x_enh)
            loss = criterion(logits, y)
        total_loss += float(loss.item()) * len(y)
        total_n += len(y)
        all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    preds = np.array([CLASSES[i] for i in probs.argmax(axis=1)])
    return total_loss / max(1, total_n), preds, probs


def train_variant(
    variant: str,
    model_name: str,
    loaders: dict[str, DataLoader],
    y_test: np.ndarray,
    device: torch.device,
    ckpt_dir: Path,
    epochs: int,
    patience: int,
    lr: float,
) -> tuple[dict, np.ndarray, np.ndarray]:
    set_seed(SEED)
    model = DeepfakeClassifier(variant=variant).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n[{model_name}] Trainable params: {trainable:,} / {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_epoch = 0
    wait = 0
    ckpt_path = ckpt_dir / f"{model_name}_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_n = 0
        for x, x_enh, y in loaders["train"]:
            x = x.to(device, non_blocking=True)
            x_enh = x_enh.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x, x_enh)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item()) * len(y)
            tr_n += len(y)
        scheduler.step()

        val_loss, val_preds, _ = predict_loader(model, loaders["valid"], device, criterion)
        y_val = np.array([CLASSES[i] for i in loaders["valid"].dataset.labels])
        val_acc = float(accuracy_score(y_val, val_preds))
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={tr_loss / tr_n:.4f} | val_loss={val_loss:.4f} | val_3cls_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch
            wait = 0
            torch.save({"epoch": epoch, "val_loss": val_loss, "state_dict": model.state_dict()}, ckpt_path)
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stopping at epoch {epoch} (best epoch {best_epoch}, val_loss={best_val_loss:.4f})")
                break

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    _, test_preds, test_probs = predict_loader(model, loaders["test"], device, criterion)

    fake_prob = test_probs[:, CLASSES.index("FAKE")]
    m = compute_metrics(y_test, test_preds, fake_prob)
    ci = bootstrap_ci(y_test, test_preds, fake_prob)
    cm = confusion_matrix(y_test, test_preds, labels=CLASSES)

    info = {
        "checkpoint": ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "point": {k: round(v, 4) for k, v in m.items()},
        "ci_95": ci,
        "confusion_matrix_labels": CLASSES,
        "confusion_matrix": cm.tolist(),
    }
    return info, test_preds, fake_prob


def paired_bootstrap_diff(
    y_true: np.ndarray,
    preds_c: np.ndarray,
    preds_other: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Paired bootstrap 95% CI for (C - other) on binary accuracy and FPR(ENHANCED-REAL)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_bin = (y_true == "FAKE").astype(int)
    pc_bin = (preds_c == "FAKE").astype(int)
    po_bin = (preds_other == "FAKE").astype(int)
    enh_m = y_true == "ENHANCED-REAL"

    point_acc_diff = float(accuracy_score(y_bin, pc_bin) - accuracy_score(y_bin, po_bin))
    point_fpr_diff = float((preds_c[enh_m] == "FAKE").mean() - (preds_other[enh_m] == "FAKE").mean())

    acc_diffs, fpr_diffs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_bin[idx]
        acc_diffs.append(float(accuracy_score(yb, pc_bin[idx]) - accuracy_score(yb, po_bin[idx])))
        em = enh_m[idx]
        if em.any():
            fpr_diffs.append(
                float((preds_c[idx][em] == "FAKE").mean() - (preds_other[idx][em] == "FAKE").mean())
            )

    return {
        "acc_binary_diff": {
            "point": round(point_acc_diff, 4),
            "ci_95": [round(float(np.percentile(acc_diffs, 2.5)), 4), round(float(np.percentile(acc_diffs, 97.5)), 4)],
        },
        "fpr_enhanced_real_diff": {
            "point": round(point_fpr_diff, 4),
            "ci_95": [round(float(np.percentile(fpr_diffs, 2.5)), 4), round(float(np.percentile(fpr_diffs, 97.5)), 4)],
        },
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fine-tune Models A, B, C on dataset.csv.")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    assert args.batch_size <= 16, "Batch size must be <= 16"
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(OUTPUT_ROOT / "dataset.csv", dtype={"image_id": str})
    tmp_backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
    data_cfg = timm.data.resolve_model_data_config(tmp_backbone)
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    loaders = {}
    for sp in ("train", "valid", "test"):
        ds = PairDataset(df[df["split"] == sp].reset_index(drop=True), transform)
        loaders[sp] = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(sp == "train"),
            num_workers=4,
            pin_memory=True,
        )

    y_train = df.loc[df["split"] == "train", "label"].to_numpy()
    y_test = df.loc[df["split"] == "test", "label"].to_numpy()

    maj_3cls = str(pd.Series(y_train).value_counts().idxmax())
    maj_acc_3cls = float((y_test == maj_3cls).mean())
    y_train_bin = (y_train == "FAKE").astype(int)
    y_test_bin = (y_test == "FAKE").astype(int)
    maj_bin = int(pd.Series(y_train_bin).value_counts().idxmax())
    maj_acc_bin = float((y_test_bin == maj_bin).mean())

    ckpt_dir = OUTPUT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    results: dict = {
        "split": "test",
        "n_test": int(len(y_test)),
        "n_bootstrap": N_BOOT,
        "seed": SEED,
        "batch_size": args.batch_size,
        "fp16": device.type == "cuda",
        "majority_baseline": {
            "3class_majority_label": maj_3cls,
            "acc_3class": round(maj_acc_3cls, 4),
            "binary_majority_label": "FAKE" if maj_bin == 1 else "not-FAKE",
            "acc_binary": round(maj_acc_bin, 4),
        },
        "models": {},
        "paired_bootstrap": {},
    }

    preds_by_variant: dict[str, np.ndarray] = {}
    for variant, model_name in [("A", "Model_A_X"), ("B", "Model_B_enhX"), ("C", "Model_C_both")]:
        info, preds, _ = train_variant(
            variant, model_name, loaders, y_test, device, ckpt_dir,
            epochs=args.epochs, patience=args.patience, lr=args.lr,
        )
        results["models"][model_name] = info
        preds_by_variant[variant] = preds

    results["paired_bootstrap"]["C_minus_A"] = paired_bootstrap_diff(
        y_test, preds_by_variant["C"], preds_by_variant["A"]
    )
    results["paired_bootstrap"]["C_minus_B"] = paired_bootstrap_diff(
        y_test, preds_by_variant["C"], preds_by_variant["B"]
    )

    out_path = OUTPUT_ROOT / "finetune_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Fine-tuned Test Summary ===")
    print(f"Majority baseline: 3-class={maj_acc_3cls:.4f} | binary={maj_acc_bin:.4f}")
    for name, info in results["models"].items():
        p = info["point"]
        ci = info["ci_95"]
        print(
            f"{name:<14} BinAcc={p['acc_binary']:.4f} {ci['acc_binary']} | "
            f"AUC={p['roc_auc_binary']:.4f} {ci['roc_auc_binary']} | "
            f"FPR_REAL={p['fpr_real']:.4f} | FPR_ENH_REAL={p['fpr_enhanced_real']:.4f} {ci['fpr_enhanced_real']}"
        )
    print("\n=== Paired Bootstrap (test) ===")
    for comp, vals in results["paired_bootstrap"].items():
        print(
            f"{comp:<10} dBinAcc={vals['acc_binary_diff']['point']:+.4f} {vals['acc_binary_diff']['ci_95']} | "
            f"dFPR_ENH_REAL={vals['fpr_enhanced_real_diff']['point']:+.4f} {vals['fpr_enhanced_real_diff']['ci_95']}"
        )
    print(f"\nSaved to {out_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
