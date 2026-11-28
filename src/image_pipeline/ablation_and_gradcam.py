"""Model C stream ablation (zeroing vs random-swap) + Grad-CAM for Models A and C.

1. Trains Model C across seeds [0, 1, 2] (backbone_lr=3e-5, head_lr=3e-4) and evaluates
   on test under:
     - full
     - blank_X_zero / blank_enhX_zero (zeroing stream features)
     - swap_X_rand  / swap_enhX_rand  (swapping stream features with a random other test sample)
   Reports argmax FPR(REAL), argmax FPR(ENHANCED-REAL), ROC-AUC, and fake recall at the
   10% combined-FPR validation-calibrated threshold. Saves to data/image/outputs/ablation_metrics.json.

2. Generates Grad-CAM (target class = FAKE) for saved Model_A_X_best.pt and Model_C_both_best.pt
   on 12 test images: 4 correct FAKE, 4 correct genuine, and 4 false positives on ENHANCED-REAL.
   Saves 3 figures under data/image/outputs/gradcam/.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

try:
    from .config import OUTPUT_ROOT, PROJECT_ROOT
    from .eval_baseline_ci import CLASSES
    from .finetune import DeepfakeClassifier, PairDataset, predict_loader
    from .robustness import BATCH_SIZE, SEEDS, mean_sd, train_one_seed
except ImportError:
    from config import OUTPUT_ROOT, PROJECT_ROOT
    from eval_baseline_ci import CLASSES
    from finetune import DeepfakeClassifier, PairDataset, predict_loader
    from robustness import BATCH_SIZE, SEEDS, mean_sd, train_one_seed


FAKE_IDX = CLASSES.index("FAKE")


@torch.no_grad()
def extract_c_stream_features(
    model: DeepfakeClassifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract (feat_x, feat_enh) tensors for all samples in loader."""
    model.eval()
    fx_list, fe_list = [], []
    use_amp = device.type == "cuda"
    for x, x_enh, _ in loader:
        x = x.to(device, non_blocking=True)
        x_enh = x_enh.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            fx_list.append(model.backbone(x).float().cpu())
            fe_list.append(model.backbone(x_enh).float().cpu())
    return torch.cat(fx_list, dim=0), torch.cat(fe_list, dim=0)


@torch.no_grad()
def eval_c_from_features(
    model: DeepfakeClassifier,
    fx: torch.Tensor,
    fe: torch.Tensor,
    y_test: np.ndarray,
    tau: float,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    logits = model.head(torch.cat([fx, fe], dim=1).to(device))
    probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
    preds = np.array([CLASSES[i] for i in probs.argmax(axis=1)])
    fake_score = probs[:, FAKE_IDX]

    y_bin = (y_test == "FAKE").astype(int)
    test_fake = y_test == "FAKE"
    test_real = y_test == "REAL"
    test_enh = y_test == "ENHANCED-REAL"
    pred_tau = fake_score >= tau

    return {
        "fpr_real": float((preds[test_real] == "FAKE").mean()),
        "fpr_enhanced_real": float((preds[test_enh] == "FAKE").mean()),
        "roc_auc_binary": float(roc_auc_score(y_bin, fake_score)),
        "cal_fake_recall": float(pred_tau[test_fake].mean()),
        "cal_fpr_real": float(pred_tau[test_real].mean()),
        "cal_fpr_enhanced_real": float(pred_tau[test_enh].mean()),
    }


def derangement_indices(n: int, seed: int) -> torch.Tensor:
    """Return a random permutation of 0..n-1 with no fixed points (perm[i] != i)."""
    rng = np.random.default_rng(seed)
    perm = np.arange(n)
    while True:
        rng.shuffle(perm)
        if not np.any(perm == np.arange(n)):
            return torch.from_numpy(perm)


def compute_gradcam_heatmap(
    model: DeepfakeClassifier,
    x: torch.Tensor,
    x_enh: torch.Tensor,
    target_class: int,
    stream: str,
) -> np.ndarray:
    """Compute 224x224 Grad-CAM heatmap in [0, 1] for model.backbone.conv_head on given stream."""
    acts: list[torch.Tensor] = []
    grads: list[torch.Tensor] = []

    target_layer = model.backbone.conv_head

    def fwd_hook(_mod, _inp, out):
        acts.append(out)

    def bwd_hook(_mod, _grad_in, grad_out):
        grads.append(grad_out[0])

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        if model.variant == "A":
            logits = model(x, x_enh)
            act_idx = 0
        else:
            # Run backbone separately so we can select stream 0 (X) or stream 1 (enh(X))
            fx = model.backbone(x)
            fe = model.backbone(x_enh)
            logits = model.head(torch.cat([fx, fe], dim=1))
            act_idx = 0 if stream == "x" else 1

        score = logits[0, target_class]
        score.backward()

        # Backward hooks fire in reverse order of forward calls for Model C
        grad_idx = len(grads) - 1 - act_idx
        a = acts[act_idx][0].detach()
        g = grads[grad_idx][0].detach()
        weights = g.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * a).sum(dim=0))
        cam_np = cam.cpu().numpy()
        cam_np = cv2.resize(cam_np, (224, 224), interpolation=cv2.INTER_CUBIC)
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np
    finally:
        h1.remove()
        h2.remove()


def overlay_cam(img_path: Path, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    bgr = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(bgr, 1.0 - alpha, heat, alpha, 0)
    rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def save_gradcam_grid(
    title: str,
    rows: list[dict],
    out_path: Path,
) -> None:
    """Save a 4-row x 4-col grid: [X | Grad-CAM A(X) | Grad-CAM C(X) | Grad-CAM C(enhX)]."""
    tile = 224
    pad = 10
    header_h = 34
    row_lbl_h = 22
    cols = 4
    n_rows = len(rows)

    w = cols * tile + (cols + 1) * pad
    h = header_h + n_rows * (tile + row_lbl_h + pad) + pad
    canvas = Image.new("RGB", (w, h), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)

    col_titles = ["Input X", "Model A Grad-CAM (X)", "Model C Grad-CAM (X)", "Model C Grad-CAM (enh(X))"]
    draw.text((pad, 6), title, fill=(240, 240, 240))
    for c, ct in enumerate(col_titles):
        draw.text((pad + c * (tile + pad), 20), ct, fill=(180, 200, 230))

    for r, item in enumerate(rows):
        y0 = header_h + pad + r * (tile + row_lbl_h + pad)
        panels = [
            Image.open(PROJECT_ROOT / item["x_path"]).convert("RGB").resize((tile, tile)),
            item["cam_a"],
            item["cam_c_x"],
            item["cam_c_enh"],
        ]
        for c, im in enumerate(panels):
            x0 = pad + c * (tile + pad)
            canvas.paste(im, (x0, y0))
        caption = (
            f"id={item['image_id']} ({item['x_version']}) | true={item['label']} | "
            f"A={item['pred_a']} (pF={item['p_fake_a']:.2f}) | "
            f"C={item['pred_c']} (pF={item['p_fake_c']:.2f})"
        )
        draw.text((pad, y0 + tile + 4), caption, fill=(220, 220, 220))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_gradcam(test_df: pd.DataFrame, transform, device: torch.device) -> list[Path]:
    ckpt_a = OUTPUT_ROOT / "checkpoints" / "Model_A_X_best.pt"
    ckpt_c = OUTPUT_ROOT / "checkpoints" / "Model_C_both_best.pt"

    model_a = DeepfakeClassifier("A").to(device)
    model_a.load_state_dict(torch.load(ckpt_a, map_location=device, weights_only=True)["state_dict"])
    model_a.eval()

    model_c = DeepfakeClassifier("C").to(device)
    model_c.load_state_dict(torch.load(ckpt_c, map_location=device, weights_only=True)["state_dict"])
    model_c.eval()

    ds = PairDataset(test_df, transform)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    crit = torch.nn.CrossEntropyLoss()
    _, preds_a, probs_a = predict_loader(model_a, loader, device, crit)
    _, preds_c, probs_c = predict_loader(model_c, loader, device, crit)

    work = test_df.copy()
    work["pred_a"] = preds_a
    work["pred_c"] = preds_c
    work["p_fake_a"] = probs_a[:, FAKE_IDX]
    work["p_fake_c"] = probs_c[:, FAKE_IDX]

    # Select 4 correct FAKE (both A & C correct), 4 correct genuine (2 REAL + 2 ENHANCED-REAL),
    # and 4 false positives on ENHANCED-REAL (predicted FAKE by C, prioritizing cases where A was right).
    fake_ok = work[(work["label"] == "FAKE") & (work["pred_a"] == "FAKE") & (work["pred_c"] == "FAKE")].head(4)
    real_ok = work[(work["label"] == "REAL") & (work["pred_a"] != "FAKE") & (work["pred_c"] != "FAKE")].head(2)
    enh_ok = work[(work["label"] == "ENHANCED-REAL") & (work["pred_a"] != "FAKE") & (work["pred_c"] != "FAKE")].head(2)
    genuine_ok = pd.concat([real_ok, enh_ok], ignore_index=True)

    fp_enh = work[(work["label"] == "ENHANCED-REAL") & (work["pred_c"] == "FAKE")].sort_values(
        by=["pred_a", "p_fake_c"], ascending=[True, False]
    ).head(4)

    groups = [
        ("Correct FAKE (4 test samples)", fake_ok, OUTPUT_ROOT / "gradcam" / "gradcam_correct_fake.png"),
        ("Correct Genuine (2 REAL + 2 ENHANCED-REAL)", genuine_ok, OUTPUT_ROOT / "gradcam" / "gradcam_correct_genuine.png"),
        ("False Positives on ENHANCED-REAL (Model C predicted FAKE)", fp_enh, OUTPUT_ROOT / "gradcam" / "gradcam_fp_enhanced_real.png"),
    ]

    saved_paths: list[Path] = []
    for title, sub_df, out_path in groups:
        rows = []
        for r in sub_df.itertuples(index=False):
            x_t = transform(Image.open(PROJECT_ROOT / r.x_path).convert("RGB")).unsqueeze(0).to(device)
            enh_t = transform(Image.open(PROJECT_ROOT / r.x_enh_path).convert("RGB")).unsqueeze(0).to(device)

            cam_a = compute_gradcam_heatmap(model_a, x_t, enh_t, FAKE_IDX, "x")
            cam_c_x = compute_gradcam_heatmap(model_c, x_t, enh_t, FAKE_IDX, "x")
            cam_c_enh = compute_gradcam_heatmap(model_c, x_t, enh_t, FAKE_IDX, "enh")

            rows.append(
                {
                    "image_id": r.image_id,
                    "x_version": r.x_version,
                    "label": r.label,
                    "x_path": r.x_path,
                    "pred_a": r.pred_a,
                    "pred_c": r.pred_c,
                    "p_fake_a": float(r.p_fake_a),
                    "p_fake_c": float(r.p_fake_c),
                    "cam_a": overlay_cam(PROJECT_ROOT / r.x_path, cam_a),
                    "cam_c_x": overlay_cam(PROJECT_ROOT / r.x_path, cam_c_x),
                    "cam_c_enh": overlay_cam(PROJECT_ROOT / r.x_enh_path, cam_c_enh),
                }
            )
        save_gradcam_grid(title, rows, out_path)
        saved_paths.append(out_path)
        print(f"Saved Grad-CAM figure: {out_path.relative_to(PROJECT_ROOT)}")

    return saved_paths


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(OUTPUT_ROOT / "dataset.csv", dtype={"image_id": str})

    tmp_backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
    data_cfg = timm.data.resolve_model_data_config(tmp_backbone)
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    loaders = {}
    for sp in ("train", "valid", "test"):
        ds = PairDataset(df[df["split"] == sp].reset_index(drop=True), transform)
        loaders[sp] = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=(sp == "train"), num_workers=4, pin_memory=True)

    y_val = df.loc[df["split"] == "valid", "label"].to_numpy()
    y_test = df.loc[df["split"] == "test", "label"].to_numpy()
    val_not_fake = y_val != "FAKE"

    cases = ["full", "blank_X_zero", "blank_enhX_zero", "swap_X_rand", "swap_enhX_rand"]
    runs_by_case: dict[str, list[dict[str, float]]] = {c: [] for c in cases}

    for seed in SEEDS:
        print(f"[Model_C_both] Training seed={seed}...")
        model, val_probs, _, _ = train_one_seed("C", seed, loaders, device)
        tau = float(np.quantile(val_probs[val_not_fake, FAKE_IDX], 0.90))

        fx, fe = extract_c_stream_features(model, loaders["test"], device)
        perm_x = derangement_indices(len(fx), seed=100 + seed)
        perm_e = derangement_indices(len(fe), seed=200 + seed)

        variants = {
            "full": (fx, fe),
            "blank_X_zero": (torch.zeros_like(fx), fe),
            "blank_enhX_zero": (fx, torch.zeros_like(fe)),
            "swap_X_rand": (fx[perm_x], fe),
            "swap_enhX_rand": (fx, fe[perm_e]),
        }
        for case_name, (vx, ve) in variants.items():
            runs_by_case[case_name].append(eval_c_from_features(model, vx, ve, y_test, tau, device))

    ablation_summary = {}
    print("\n=== Model C Stream Ablation (seeds 0,1,2; mean ± sd) ===")
    print(f"{'Case':<17} {'FPR_REAL':<15} {'FPR_ENH_REAL':<15} {'ROC-AUC':<15} {'CalFakeRec':<15}")
    print("-" * 77)
    for case_name in cases:
        runs = runs_by_case[case_name]
        summary = {
            m: mean_sd([r[m] for r in runs])
            for m in ("fpr_real", "fpr_enhanced_real", "roc_auc_binary", "cal_fake_recall", "cal_fpr_real", "cal_fpr_enhanced_real")
        }
        ablation_summary[case_name] = {"per_seed": runs, "summary": summary}
        print(
            f"{case_name:<17} "
            f"{summary['fpr_real']['mean']:.4f}±{summary['fpr_real']['sd']:.4f}  "
            f"{summary['fpr_enhanced_real']['mean']:.4f}±{summary['fpr_enhanced_real']['sd']:.4f}  "
            f"{summary['roc_auc_binary']['mean']:.4f}±{summary['roc_auc_binary']['sd']:.4f}  "
            f"{summary['cal_fake_recall']['mean']:.4f}±{summary['cal_fake_recall']['sd']:.4f}"
        )

    out_json = OUTPUT_ROOT / "ablation_metrics.json"
    out_json.write_text(json.dumps({"seeds": SEEDS, "model_c_ablation": ablation_summary}, indent=2), encoding="utf-8")
    print(f"\nSaved ablation metrics to {out_json.relative_to(PROJECT_ROOT)}")

    test_df = df[df["split"] == "test"].reset_index(drop=True)
    run_gradcam(test_df, transform, device)


if __name__ == "__main__":
    main()
