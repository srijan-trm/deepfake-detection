"""Screen and evaluate training variants (v1, v2, v3, v4) on train/val only.

Variants:
  v1: Binary FAKE vs not-FAKE head (BCEWithLogitsLoss) instead of 3-class.
  v2: 3-class + consistency loss lambda * (logit_FAKE(deg) - logit_FAKE(enh))^2 (lambda=1.0) on genuine crops.
  v3: Model C only: stream dropout (p=0.3), auxiliary per-stream heads (weight 0.3), fusion [f_X, f_enh, |f_X - f_enh|].
  v4: v1 + v2 (binary head + consistency loss lambda=1.0).

Never loads or evaluates on the test split.
Logs every run to results/variant_runs.log, saves metrics to results/video_variants_metrics.json,
and saves per-crop validation predictions to results/video_variants_val_predictions.csv.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.image_pipeline.config import PROJECT_ROOT
from src.image_pipeline.eval_baseline_ci import CLASSES, N_BOOT
from src.image_pipeline.finetune import DeepfakeClassifier, PairDataset, set_seed
from src.image_pipeline.robustness import BACKBONE_LR, BATCH_SIZE, EPOCHS, HEAD_LR, PATIENCE
from src.train.train_and_eval_video import aggregate_video_probs, cluster_bootstrap_by_video


FAKE_IDX = CLASSES.index("FAKE")
CONSISTENCY_LAMBDA = 1.0


class ConsistencyTrainDataset(Dataset):
    """Dataset yielding paired (REAL, ENHANCED-REAL) genuine crops and single FAKE crops."""

    def __init__(self, train_df: pd.DataFrame, transform) -> None:
        self.transform = transform
        self.items: list[dict] = []

        real_df = train_df[train_df["label"] == "REAL"].set_index("crop_id")
        er_df = train_df[train_df["label"] == "ENHANCED-REAL"].set_index("crop_id")
        common_ids = real_df.index.intersection(er_df.index)
        for cid in common_ids:
            r_row = real_df.loc[cid]
            e_row = er_df.loc[cid]
            self.items.append(
                {
                    "is_pair": 1,
                    "x1": str(r_row["x_path"]),
                    "xe1": str(r_row["x_enh_path"]),
                    "y1": CLASSES.index("REAL"),
                    "x2": str(e_row["x_path"]),
                    "xe2": str(e_row["x_enh_path"]),
                    "y2": CLASSES.index("ENHANCED-REAL"),
                }
            )

        fake_df = train_df[train_df["label"] == "FAKE"]
        for r in fake_df.itertuples(index=False):
            self.items.append(
                {
                    "is_pair": 0,
                    "x1": str(r.x_path),
                    "xe1": str(r.x_enh_path),
                    "y1": FAKE_IDX,
                    "x2": str(r.x_path),
                    "xe2": str(r.x_enh_path),
                    "y2": FAKE_IDX,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def _load(self, rel_path: str) -> torch.Tensor:
        return self.transform(Image.open(PROJECT_ROOT / rel_path).convert("RGB"))

    def __getitem__(self, idx: int):
        it = self.items[idx]
        return (
            self._load(it["x1"]),
            self._load(it["xe1"]),
            it["y1"],
            self._load(it["x2"]),
            self._load(it["xe2"]),
            it["y2"],
            it["is_pair"],
        )


class ModelC_V3(nn.Module):
    """Model C with stream dropout (p=0.3), auxiliary per-stream heads, and [f_X, f_enh, |f_X - f_enh|] fusion."""

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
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


@torch.no_grad()
def predict_val(model: nn.Module, val_loader: DataLoader, device: torch.device, is_binary: bool) -> np.ndarray:
    """Return validation probabilities of shape (N, 3) where [:, FAKE_IDX] is P(FAKE)."""
    model.eval()
    all_probs = []
    use_amp = device.type == "cuda"
    for x, x_enh, _ in val_loader:
        x = x.to(device, non_blocking=True)
        x_enh = x_enh.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x, x_enh)
        if is_binary:
            p_fake = torch.sigmoid(logits.float().squeeze(1)).cpu().numpy()
            p_not = 1.0 - p_fake
            # Store as [p_not_fake, 0.0, p_fake] so argmax & [:, FAKE_IDX] work uniformly
            probs = np.stack([p_not, np.zeros_like(p_fake), p_fake], axis=1)
        else:
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        all_probs.append(probs)
    return np.concatenate(all_probs, axis=0)


def train_variant_seed(
    train_variant: str,
    arch_variant: str,
    seed: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_y_bin: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, float, int, float]:
    """Train one (train_variant, arch_variant, seed) with early stopping on validation AUC."""
    t0 = time.time()
    set_seed(seed)
    is_binary = train_variant in ("v1", "v4")
    use_consistency = train_variant in ("v2", "v4")

    if train_variant == "v3":
        assert arch_variant == "C"
        model: nn.Module = ModelC_V3(stream_dropout=0.3, num_classes=3).to(device)
    else:
        model = DeepfakeClassifier(variant=arch_variant, num_classes=(1 if is_binary else 3)).to(device)

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": BACKBONE_LR},
            {"params": head_params, "lr": HEAD_LR},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion: nn.Module = nn.BCEWithLogitsLoss() if is_binary else nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_auc = -1.0
    best_epoch = 0
    best_state = None
    wait = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        if use_consistency:
            for x1, xe1, y1, x2, xe2, y2, is_pair in train_loader:
                x1 = x1.to(device, non_blocking=True)
                xe1 = xe1.to(device, non_blocking=True)
                y1 = y1.to(device, non_blocking=True)
                x2 = x2.to(device, non_blocking=True)
                xe2 = xe2.to(device, non_blocking=True)
                y2 = y2.to(device, non_blocking=True)
                is_pair_b = is_pair.to(device, non_blocking=True).bool()

                # Build classification batch: both (1, 2) for pairs, (1) only for fakes
                x_all = torch.cat([x1, x2[is_pair_b]], dim=0)
                xe_all = torch.cat([xe1, xe2[is_pair_b]], dim=0)
                y_all = torch.cat([y1, y2[is_pair_b]], dim=0)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x_all, xe_all)
                    if is_binary:
                        cls_loss = criterion(logits.squeeze(1), (y_all == FAKE_IDX).float())
                    else:
                        cls_loss = criterion(logits, y_all)

                    if is_pair_b.any():
                        n1 = x1.size(0)
                        logits_1 = logits[:n1][is_pair_b]
                        logits_2 = logits[n1:]
                        lf1 = logits_1.squeeze(1) if is_binary else logits_1[:, FAKE_IDX]
                        lf2 = logits_2.squeeze(1) if is_binary else logits_2[:, FAKE_IDX]
                        cons_loss = torch.mean((lf1 - lf2) ** 2)
                    else:
                        cons_loss = logits.sum() * 0.0
                    loss = cls_loss + CONSISTENCY_LAMBDA * cons_loss

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        else:
            for x, x_enh, y in train_loader:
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

        ep_probs = predict_val(model, val_loader, device, is_binary=is_binary)
        val_auc = float(roc_auc_score(val_y_bin, ep_probs[:, FAKE_IDX]))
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
    val_probs = predict_val(model, val_loader, device, is_binary=is_binary)
    elapsed = time.time() - t0
    return val_probs, elapsed, best_epoch, best_val_auc


def eval_predictions(
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    boot_crop_idx: list[np.ndarray],
    boot_vl_idx: list[np.ndarray],
) -> dict:
    """Compute crop and video-level (mean) AUC, paired FPR gap, and calibrated recall with cluster bootstrap CIs."""
    crop_y = val_df["label"].to_numpy()
    crop_y_bin = (crop_y == "FAKE").astype(int)
    crop_p_fake = val_probs[:, FAKE_IDX]
    crop_def_fake = val_probs.argmax(axis=1) == FAKE_IDX

    v_y, v_preds, v_probs, _ = aggregate_video_probs(val_df, val_probs)
    v_y_bin = (v_y == "FAKE").astype(int)
    v_p_fake = v_probs[:, FAKE_IDX]
    v_def_fake = v_preds == "FAKE"

    def summarize_level(y_arr, y_bin, p_fake, def_fake, b_idx_list):
        auc = float(roc_auc_score(y_bin, p_fake))
        b_aucs = [float(roc_auc_score(y_bin[idx], p_fake[idx])) for idx in b_idx_list]

        def fpr_gap(yt, pred_fake):
            return float(pred_fake[yt == "ENHANCED-REAL"].mean() - pred_fake[yt == "REAL"].mean())

        gap_def = fpr_gap(y_arr, def_fake)
        b_gap_def = [fpr_gap(y_arr[idx], def_fake[idx]) for idx in b_idx_list]

        tau = float(np.quantile(p_fake[y_arr != "FAKE"], 0.90))
        cal_fake = p_fake >= tau
        gap_cal = fpr_gap(y_arr, cal_fake)
        rec_cal = float(cal_fake[y_arr == "FAKE"].mean())

        b_gap_cal, b_rec_cal = [], []
        for idx in b_idx_list:
            yt = y_arr[idx]
            pt = p_fake[idx]
            tb = float(np.quantile(pt[yt != "FAKE"], 0.90))
            cf = pt >= tb
            b_gap_cal.append(fpr_gap(yt, cf))
            b_rec_cal.append(float(cf[yt == "FAKE"].mean()))

        def ci(arr):
            return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

        return {
            "auc": round(auc, 4),
            "auc_ci": ci(b_aucs),
            "fpr_gap_default": round(gap_def, 4),
            "fpr_gap_default_ci": ci(b_gap_def),
            "tau_10pct": round(tau, 4),
            "fpr_gap_cal10": round(gap_cal, 4),
            "fpr_gap_cal10_ci": ci(b_gap_cal),
            "cal_fake_recall": round(rec_cal, 4),
            "cal_fake_recall_ci": ci(b_rec_cal),
        }

    return {
        "crop": summarize_level(crop_y, crop_y_bin, crop_p_fake, crop_def_fake, boot_crop_idx),
        "video": summarize_level(v_y, v_y_bin, v_p_fake, v_def_fake, boot_vl_idx),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train and evaluate video variants v1-v4 on train/val only.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--variants", nargs="+", default=["v1", "v2", "v3", "v4"])
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv("data/enhanced/dataset.csv")
    man = pd.read_csv("manifest.csv").set_index("path")["split"].to_dict()
    assert (df["video"].map(man) == df["split"]).all(), "dataset.csv splits do not match manifest.csv"
    df = df[df["split"].isin(["train", "val"])].reset_index(drop=True)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    val_y_bin = (val_df["label"] == "FAKE").astype(int).to_numpy()

    tmp_backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
    transform = timm.data.create_transform(**timm.data.resolve_model_data_config(tmp_backbone), is_training=False)

    std_train_loader = DataLoader(
        PairDataset(train_df, transform), batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True
    )
    cons_train_loader = DataLoader(
        ConsistencyTrainDataset(train_df, transform), batch_size=12, shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        PairDataset(val_df, transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True
    )

    # Precompute paired cluster bootstrap indices by video
    rng = np.random.default_rng(42)
    unique_vids = np.unique(val_df["video"].to_numpy())
    boot_vids = [rng.choice(unique_vids, size=len(unique_vids), replace=True) for _ in range(N_BOOT)]

    crop_vids = val_df["video"].to_numpy()
    vid_to_crop = {v: np.where(crop_vids == v)[0] for v in unique_vids}
    boot_crop_idx = [np.concatenate([vid_to_crop[v] for v in sv]) for sv in boot_vids]

    vl_groups = list(val_df.groupby(["video", "label"], sort=False))
    vl_vids = np.array([k[0] for k, _ in vl_groups])
    vid_to_vl = {v: np.where(vl_vids == v)[0] for v in unique_vids}
    boot_vl_idx = [np.concatenate([vid_to_vl[v] for v in sv]) for sv in boot_vids]

    pred_df = val_df[["crop_id", "video", "pair_id", "frame_idx", "split", "label", "x_version", "low_id"]].copy()
    log_path = Path("results/variant_runs.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Baseline reference from saved val predictions (same seeds)
    base_pred_df = pd.read_csv("results/video_val_predictions.csv")
    arch_map = {"A": "Model_A_X", "B": "Model_B_enhX", "C": "Model_C_both"}
    baseline_metrics: dict[str, dict] = {}
    for arch, mname in arch_map.items():
        seed_probs = [
            base_pred_df[[f"{mname}_seed{s}_p_{c}" for c in CLASSES]].to_numpy()
            for s in args.seeds
        ]
        baseline_metrics[arch] = eval_predictions(val_df, np.mean(seed_probs, axis=0), boot_crop_idx, boot_vl_idx)

    variant_archs = {
        "v1": ["A", "B", "C"],
        "v2": ["A", "B", "C"],
        "v3": ["C"],
        "v4": ["A", "B", "C"],
    }

    all_results: dict = {
        "seeds": args.seeds,
        "baseline": baseline_metrics,
        "variants": {},
        "selection": {},
    }

    for tv in args.variants:
        all_results["variants"][tv] = {}
        all_results["selection"][tv] = {}
        for arch in variant_archs[tv]:
            mname = f"{tv}_{arch_map[arch]}"
            tr_loader = cons_train_loader if tv in ("v2", "v4") else std_train_loader
            seed_probs_list = []
            run_records = []

            for seed in args.seeds:
                print(f"[{mname}] Training seed={seed}...")
                probs, elapsed, best_ep, best_auc = train_variant_seed(
                    tv, arch, seed, tr_loader, val_loader, val_y_bin, device
                )
                print(f"[{mname}] seed={seed} done in {elapsed:.2f}s | best_epoch={best_ep} | best_val_auc={best_auc:.4f}")
                seed_probs_list.append(probs)
                pred_df[f"{mname}_seed{seed}_p_FAKE"] = np.round(probs[:, FAKE_IDX], 6)
                pred_df[f"{mname}_seed{seed}_pred"] = [CLASSES[i] for i in probs.argmax(axis=1)]

                rec = {
                    "date": datetime.now(timezone.utc).isoformat(),
                    "variant": tv,
                    "arch": arch,
                    "seed": seed,
                    "train_time_sec": round(elapsed, 2),
                    "best_epoch": best_ep,
                    "best_val_auc": round(best_auc, 4),
                    "batch_size": 12 if tv in ("v2", "v4") else BATCH_SIZE,
                    "backbone_lr": BACKBONE_LR,
                    "head_lr": HEAD_LR,
                    "epochs": EPOCHS,
                    "patience": PATIENCE,
                }
                run_records.append(rec)
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")

            ens_probs = np.mean(seed_probs_list, axis=0)
            pred_df[f"{mname}_p_FAKE"] = np.round(ens_probs[:, FAKE_IDX], 6)
            metrics = eval_predictions(val_df, ens_probs, boot_crop_idx, boot_vl_idx)
            all_results["variants"][tv][arch] = {"runs": run_records, **metrics}

            # Selection rule: AUC within 0.01 of baseline AND smaller FPR gap
            base = baseline_metrics[arch]
            sel = {}
            for lvl in ("crop", "video"):
                auc_ok = metrics[lvl]["auc"] >= base[lvl]["auc"] - 0.01
                gap_def_smaller = abs(metrics[lvl]["fpr_gap_default"]) < abs(base[lvl]["fpr_gap_default"])
                gap_cal_smaller = abs(metrics[lvl]["fpr_gap_cal10"]) < abs(base[lvl]["fpr_gap_cal10"])
                sel[lvl] = {
                    "auc_within_0.01": auc_ok,
                    "gap_default_smaller": gap_def_smaller,
                    "gap_cal10_smaller": gap_cal_smaller,
                    "keep_default": bool(auc_ok and gap_def_smaller),
                    "keep_cal10": bool(auc_ok and gap_cal_smaller),
                }
            all_results["selection"][tv][arch] = sel

    out_json = Path("results/video_variants_metrics.json")
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    out_csv = Path("results/video_variants_val_predictions.csv")
    pred_df.to_csv(out_csv, index=False)

    print("\n=== SUMMARY (VAL) ===")
    for tv, archs in all_results["variants"].items():
        for arch, res in archs.items():
            c, v = res["crop"], res["video"]
            s = all_results["selection"][tv][arch]
            print(
                f"{tv}_{arch} | "
                f"CROP: AUC={c['auc']:.4f} {c['auc_ci']} gap_def={c['fpr_gap_default']:+.4f} {c['fpr_gap_default_ci']} "
                f"gap_cal={c['fpr_gap_cal10']:+.4f} {c['fpr_gap_cal10_ci']} CalRec={c['cal_fake_recall']:.4f} | "
                f"VIDEO: AUC={v['auc']:.4f} {v['auc_ci']} gap_def={v['fpr_gap_default']:+.4f} {v['fpr_gap_default_ci']} "
                f"gap_cal={v['fpr_gap_cal10']:+.4f} {v['fpr_gap_cal10_ci']} CalRec={v['cal_fake_recall']:.4f} | "
                f"keep(crop_cal={s['crop']['keep_cal10']}, vid_cal={s['video']['keep_cal10']})"
            )


if __name__ == "__main__":
    main()
