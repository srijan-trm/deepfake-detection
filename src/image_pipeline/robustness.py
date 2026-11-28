"""Robustness evaluation for fine-tuned Models A, B, and C.

1. Retrains A, B, C with seeds [0, 1, 2] using 10x lower LR for the unfrozen
   backbone block (backbone lr=3e-5, head lr=3e-4) and reports mean ± sd on test.
2. On valid, picks P(FAKE) threshold giving 10% combined FPR over REAL + ENHANCED-REAL,
   applies it to test, and reports fake recall, FPR(REAL), and FPR(ENHANCED-REAL).
3. For Model C on test, blanks each stream in turn (zeros its features) and reports
   FPR(ENHANCED-REAL) and FPR(REAL).

Saves results to data/image/outputs/robustness_metrics.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from .config import OUTPUT_ROOT, PROJECT_ROOT
    from .eval_baseline_ci import CLASSES, compute_metrics
    from .finetune import DeepfakeClassifier, PairDataset, predict_loader, set_seed
except ImportError:
    from config import OUTPUT_ROOT, PROJECT_ROOT
    from eval_baseline_ci import CLASSES, compute_metrics
    from finetune import DeepfakeClassifier, PairDataset, predict_loader, set_seed


SEEDS = [0, 1, 2]
HEAD_LR = 3e-4
BACKBONE_LR = 3e-5  # 10x lower than head LR
EPOCHS = 20
PATIENCE = 5
BATCH_SIZE = 16


@torch.no_grad()
def predict_c_ablated(
    model: DeepfakeClassifier,
    loader: DataLoader,
    device: torch.device,
    blank_stream: str | None,
) -> np.ndarray:
    """Run Model C on loader, optionally zeroing 'x' or 'enh' stream features."""
    model.eval()
    all_probs = []
    use_amp = device.type == "cuda"

    for x, x_enh, _ in loader:
        x = x.to(device, non_blocking=True)
        x_enh = x_enh.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            fx = model.backbone(x)
            fe = model.backbone(x_enh)
            if blank_stream == "x":
                fx = torch.zeros_like(fx)
            elif blank_stream == "enh":
                fe = torch.zeros_like(fe)
            logits = model.head(torch.cat([fx, fe], dim=1))
        all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    return np.array([CLASSES[i] for i in probs.argmax(axis=1)])


def train_one_seed(
    variant: str,
    seed: int,
    loaders: dict[str, DataLoader],
    device: torch.device,
) -> tuple[DeepfakeClassifier, np.ndarray, np.ndarray, np.ndarray]:
    set_seed(seed)
    model = DeepfakeClassifier(variant=variant).to(device)

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": BACKBONE_LR},
            {"params": head_params, "lr": HEAD_LR},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_state = None
    wait = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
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
        scheduler.step()

        val_loss, _, _ = predict_loader(model, loaders["valid"], device, criterion)
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    _, _, val_probs = predict_loader(model, loaders["valid"], device, criterion)
    _, test_preds, test_probs = predict_loader(model, loaders["test"], device, criterion)
    return model, val_probs, test_preds, test_probs


def mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)), 4),
    }


def main() -> None:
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
            batch_size=BATCH_SIZE,
            shuffle=(sp == "train"),
            num_workers=4,
            pin_memory=True,
        )

    y_val = df.loc[df["split"] == "valid", "label"].to_numpy()
    y_test = df.loc[df["split"] == "test", "label"].to_numpy()
    fake_idx = CLASSES.index("FAKE")

    val_not_fake = y_val != "FAKE"
    test_fake = y_test == "FAKE"
    test_real = y_test == "REAL"
    test_enh_real = y_test == "ENHANCED-REAL"

    results: dict = {
        "seeds": SEEDS,
        "head_lr": HEAD_LR,
        "backbone_lr": BACKBONE_LR,
        "sd_ddof": 1,
        "models": {},
        "model_c_ablation": {},
    }

    c_ablation_runs: dict[str, list[dict[str, float]]] = {"full": [], "blank_X": [], "blank_enhX": []}

    for variant, model_name in [("A", "Model_A_X"), ("B", "Model_B_enhX"), ("C", "Model_C_both")]:
        per_seed = []
        for seed in SEEDS:
            print(f"[{model_name}] Training seed={seed}...")
            model, val_probs, test_preds, test_probs = train_one_seed(variant, seed, loaders, device)

            val_fake_score = val_probs[:, fake_idx]
            test_fake_score = test_probs[:, fake_idx]

            # Argmax metrics on test
            m = compute_metrics(y_test, test_preds, test_fake_score)

            # Threshold calibrated on valid for 10% combined FPR over REAL + ENHANCED-REAL
            tau = float(np.quantile(val_fake_score[val_not_fake], 0.90))
            val_cal_fpr = float((val_fake_score[val_not_fake] >= tau).mean())
            pred_tau = test_fake_score >= tau

            cal_metrics = {
                "threshold": round(tau, 4),
                "valid_combined_fpr": round(val_cal_fpr, 4),
                "test_fake_recall": round(float(pred_tau[test_fake].mean()), 4),
                "test_fpr_real": round(float(pred_tau[test_real].mean()), 4),
                "test_fpr_enhanced_real": round(float(pred_tau[test_enh_real].mean()), 4),
            }

            per_seed.append(
                {
                    "seed": seed,
                    "argmax": {k: round(v, 4) for k, v in m.items()},
                    "calibrated_10pct_fpr": cal_metrics,
                }
            )

            if variant == "C":
                for case_name, blank in [("full", None), ("blank_X", "x"), ("blank_enhX", "enh")]:
                    ab_preds = predict_c_ablated(model, loaders["test"], device, blank)
                    c_ablation_runs[case_name].append(
                        {
                            "fpr_real": float((ab_preds[test_real] == "FAKE").mean()),
                            "fpr_enhanced_real": float((ab_preds[test_enh_real] == "FAKE").mean()),
                        }
                    )

        results["models"][model_name] = {
            "per_seed": per_seed,
            "argmax_summary": {
                k: mean_sd([r["argmax"][k] for r in per_seed])
                for k in ("acc_binary", "roc_auc_binary", "fpr_real", "fpr_enhanced_real")
            },
            "calibrated_10pct_summary": {
                k: mean_sd([r["calibrated_10pct_fpr"][k] for r in per_seed])
                for k in ("threshold", "test_fake_recall", "test_fpr_real", "test_fpr_enhanced_real")
            },
        }

    for case_name, runs in c_ablation_runs.items():
        results["model_c_ablation"][case_name] = {
            "per_seed": [{k: round(v, 4) for k, v in r.items()} for r in runs],
            "summary": {
                "fpr_real": mean_sd([r["fpr_real"] for r in runs]),
                "fpr_enhanced_real": mean_sd([r["fpr_enhanced_real"] for r in runs]),
            },
        }

    out_path = OUTPUT_ROOT / "robustness_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== (1) Multi-seed Fine-tuned Test Summary (mean ± sd, seeds 0,1,2) ===")
    for name, info in results["models"].items():
        s = info["argmax_summary"]
        print(
            f"{name:<14} BinAcc={s['acc_binary']['mean']:.4f}±{s['acc_binary']['sd']:.4f} | "
            f"AUC={s['roc_auc_binary']['mean']:.4f}±{s['roc_auc_binary']['sd']:.4f} | "
            f"FPR_REAL={s['fpr_real']['mean']:.4f}±{s['fpr_real']['sd']:.4f} | "
            f"FPR_ENH_REAL={s['fpr_enhanced_real']['mean']:.4f}±{s['fpr_enhanced_real']['sd']:.4f}"
        )

    print("\n=== (2) 10% Combined-FPR Valid-Calibrated Threshold on Test (mean ± sd) ===")
    for name, info in results["models"].items():
        c = info["calibrated_10pct_summary"]
        print(
            f"{name:<14} tau={c['threshold']['mean']:.4f} | "
            f"FakeRecall={c['test_fake_recall']['mean']:.4f}±{c['test_fake_recall']['sd']:.4f} | "
            f"FPR_REAL={c['test_fpr_real']['mean']:.4f}±{c['test_fpr_real']['sd']:.4f} | "
            f"FPR_ENH_REAL={c['test_fpr_enhanced_real']['mean']:.4f}±{c['test_fpr_enhanced_real']['sd']:.4f}"
        )

    print("\n=== (3) Model C Stream Ablation on Test (mean ± sd) ===")
    for case_name, info in results["model_c_ablation"].items():
        s = info["summary"]
        print(
            f"{case_name:<12} FPR_REAL={s['fpr_real']['mean']:.4f}±{s['fpr_real']['sd']:.4f} | "
            f"FPR_ENH_REAL={s['fpr_enhanced_real']['mean']:.4f}±{s['fpr_enhanced_real']['sd']:.4f}"
        )

    print(f"\nSaved to {out_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
