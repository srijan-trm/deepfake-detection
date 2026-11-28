"""Evaluate cached-feature sklearn baselines with 1000-resample bootstrap 95% CIs.

Loads cached feats_x.npy / feats_enh.npy and dataset.csv, fits the exact same
StandardScaler + LogisticRegression models on train, and evaluates on test:
  - Bootstrap 95% CIs (1000 resamples) for binary accuracy, ROC-AUC, FPR(ENHANCED-REAL)
  - Side-by-side FPR on REAL and ENHANCED-REAL
  - 3-class confusion matrix per model (labels: REAL, ENHANCED-REAL, FAKE)
  - Majority-class baseline accuracy (both 3-class and binary)

Saves results to data/image/outputs/baseline_metrics_ci.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .config import OUTPUT_ROOT, PROJECT_ROOT
except ImportError:
    from config import OUTPUT_ROOT, PROJECT_ROOT


SEED = 42
N_BOOT = 1000
CLASSES = ["REAL", "ENHANCED-REAL", "FAKE"]


def compute_metrics(y_true: np.ndarray, preds: np.ndarray, fake_prob: np.ndarray) -> dict[str, float]:
    y_bin = (y_true == "FAKE").astype(int)
    pred_bin = (preds == "FAKE").astype(int)
    enh_real_m = y_true == "ENHANCED-REAL"
    real_m = y_true == "REAL"
    return {
        "acc_3class": float(accuracy_score(y_true, preds)),
        "acc_binary": float(accuracy_score(y_bin, pred_bin)),
        "roc_auc_binary": float(roc_auc_score(y_bin, fake_prob)),
        "fpr_real": float((preds[real_m] == "FAKE").mean()),
        "fpr_enhanced_real": float((preds[enh_real_m] == "FAKE").mean()),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    preds: np.ndarray,
    fake_prob: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_bin = (y_true == "FAKE").astype(int)
    pred_bin = (preds == "FAKE").astype(int)

    accs, aucs, fprs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_bin[idx]
        pb = pred_bin[idx]
        fp = fake_prob[idx]
        yt = y_true[idx]
        pr = preds[idx]

        accs.append(float(accuracy_score(yb, pb)))
        if len(np.unique(yb)) == 2:
            aucs.append(float(roc_auc_score(yb, fp)))
        enh_m = yt == "ENHANCED-REAL"
        if enh_m.any():
            fprs.append(float((pr[enh_m] == "FAKE").mean()))

    return {
        "acc_binary": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
        "roc_auc_binary": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "fpr_enhanced_real": [round(float(np.percentile(fprs, 2.5)), 4), round(float(np.percentile(fprs, 97.5)), 4)],
    }


def main() -> None:
    df = pd.read_csv(OUTPUT_ROOT / "dataset.csv", dtype={"image_id": str})
    feats_x = np.load(OUTPUT_ROOT / "features" / "feats_x.npy")
    feats_enh = np.load(OUTPUT_ROOT / "features" / "feats_enh.npy")
    feats_both = np.hstack([feats_x, feats_enh])

    train_m = (df["split"] == "train").to_numpy()
    test_m = (df["split"] == "test").to_numpy()
    y_train = df.loc[train_m, "label"].to_numpy()
    y_test = df.loc[test_m, "label"].to_numpy()

    # Majority-class baseline on test (derived from train majority class)
    train_counts = pd.Series(y_train).value_counts()
    maj_3cls = str(train_counts.idxmax())
    maj_acc_3cls = float((y_test == maj_3cls).mean())

    y_train_bin = (y_train == "FAKE").astype(int)
    y_test_bin = (y_test == "FAKE").astype(int)
    maj_bin = int(pd.Series(y_train_bin).value_counts().idxmax())
    maj_acc_bin = float((y_test_bin == maj_bin).mean())

    results: dict = {
        "split": "test",
        "n_test": int(len(y_test)),
        "n_bootstrap": N_BOOT,
        "classes": CLASSES,
        "majority_baseline": {
            "3class_majority_label": maj_3cls,
            "acc_3class": round(maj_acc_3cls, 4),
            "binary_majority_label": "FAKE" if maj_bin == 1 else "not-FAKE",
            "acc_binary": round(maj_acc_bin, 4),
        },
        "models": {},
    }

    print(
        f"Majority baseline (test, N={len(y_test)}): "
        f"3-class={maj_acc_3cls:.4f} ({maj_3cls}) | "
        f"binary={maj_acc_bin:.4f} ({'FAKE' if maj_bin == 1 else 'not-FAKE'})"
    )
    print()
    print(
        f"{'Model':<14} {'BinAcc (95% CI)':<22} {'ROC-AUC (95% CI)':<22} "
        f"{'FPR_REAL':<10} {'FPR_ENH_REAL (95% CI)':<24}"
    )
    print("-" * 96)

    for name, mat in [("Model_A_X", feats_x), ("Model_B_enhX", feats_enh), ("Model_C_both", feats_both)]:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=SEED),
        )
        clf.fit(mat[train_m], y_train)

        preds = clf.predict(mat[test_m])
        probs = clf.predict_proba(mat[test_m])
        fake_idx = list(clf.classes_).index("FAKE")
        fake_prob = probs[:, fake_idx]

        m = compute_metrics(y_test, preds, fake_prob)
        ci = bootstrap_ci(y_test, preds, fake_prob)
        cm = confusion_matrix(y_test, preds, labels=CLASSES)

        results["models"][name] = {
            "point": {k: round(v, 4) for k, v in m.items()},
            "ci_95": ci,
            "confusion_matrix_labels": CLASSES,
            "confusion_matrix": cm.tolist(),
        }

        acc_str = f"{m['acc_binary']:.4f} [{ci['acc_binary'][0]:.4f}, {ci['acc_binary'][1]:.4f}]"
        auc_str = f"{m['roc_auc_binary']:.4f} [{ci['roc_auc_binary'][0]:.4f}, {ci['roc_auc_binary'][1]:.4f}]"
        fpr_enh_str = (
            f"{m['fpr_enhanced_real']:.4f} "
            f"[{ci['fpr_enhanced_real'][0]:.4f}, {ci['fpr_enhanced_real'][1]:.4f}]"
        )
        print(f"{name:<14} {acc_str:<22} {auc_str:<22} {m['fpr_real']:<10.4f} {fpr_enh_str:<24}")

    print("\n3-class confusion matrices (rows=true, cols=pred; order=REAL, ENHANCED-REAL, FAKE):")
    for name, info in results["models"].items():
        print(f"\n[{name}] (3-class acc={info['point']['acc_3class']:.4f})")
        cm_df = pd.DataFrame(info["confusion_matrix"], index=CLASSES, columns=CLASSES)
        print(cm_df)

    out_path = OUTPUT_ROOT / "baseline_metrics_ci.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
