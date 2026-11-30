"""Grad-CAM explanations for video DeepfakeClassifier checkpoints (EfficientNet-B0).

Backbone: efficientnet_b0 (CNN).
Hooked layer: model.backbone.conv_head (last conv layer of each stream).

Usage:
  python -m src.explain.gradcam
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy.stats import spearmanr

from src.image_pipeline.config import PROJECT_ROOT
from src.image_pipeline.eval_baseline_ci import CLASSES
from src.image_pipeline.finetune import DeepfakeClassifier
from src.train.train_and_eval_video import FAKE_IDX, build_model


def load_checkpoint_model(
    ckpt_path: Path, device: torch.device
) -> tuple[torch.nn.Module, object, bool, dict]:
    """Load model, inference transform, is_binary flag, and metadata from a .pt checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model, is_binary = build_model(cfg["train_variant"], cfg["arch_variant"])
    model.load_state_dict({k: v.to(device) for k, v in ckpt["model_state_dict"].items()})
    model = model.to(device)
    model.eval()

    norm = ckpt["normalisation"]
    transform = timm.data.create_transform(
        input_size=tuple(ckpt["input_size"]),
        mean=tuple(norm["mean"]),
        std=tuple(norm["std"]),
        interpolation=norm["interpolation"],
        crop_pct=norm["crop_pct"],
        is_training=False,
    )
    return model, transform, is_binary, ckpt


def compute_gradcam_and_prob(
    model: torch.nn.Module,
    x_t: torch.Tensor,
    x_enh_t: torch.Tensor,
    target_class: int = FAKE_IDX,
    is_binary: bool = False,
) -> tuple[dict[str, np.ndarray], float]:
    """Compute 224x224 Grad-CAM heatmaps in [0, 1] for model.backbone.conv_head and P(FAKE)."""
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
        variant = getattr(model, "variant", "C")
        streams = ["x"] if variant == "A" else ["x", "enh"]

        model.zero_grad(set_to_none=True)
        if variant == "A":
            logits = model(x_t, x_enh_t)
        else:
            fx = model.backbone(x_t)
            fe = model.backbone(x_enh_t)
            logits = model.head(torch.cat([fx, fe], dim=1))

        with torch.no_grad():
            if is_binary:
                p_fake = float(torch.sigmoid(logits[0, 0]).item())
            else:
                p_fake = float(torch.softmax(logits[0].float(), dim=0)[FAKE_IDX].item())

        score = logits[0, 0] if is_binary else logits[0, target_class]
        score.backward()

        heatmaps: dict[str, np.ndarray] = {}
        for act_idx, stream_name in enumerate(streams):
            grad_idx = len(grads) - 1 - act_idx
            a = acts[act_idx][0].detach()
            g = grads[grad_idx][0].detach()
            weights = g.mean(dim=(1, 2), keepdim=True)
            cam = F.relu((weights * a).sum(dim=0))
            cam_np = cam.cpu().numpy()
            cam_np = cv2.resize(cam_np, (224, 224), interpolation=cv2.INTER_CUBIC)
            cmin, cmax = cam_np.min(), cam_np.max()
            if cmax > cmin:
                cam_np = (cam_np - cmin) / (cmax - cmin)
            else:
                cam_np = np.zeros_like(cam_np)
            heatmaps[stream_name] = cam_np.astype(np.float32)

        return heatmaps, p_fake
    finally:
        h1.remove()
        h2.remove()


def explain_crop_from_checkpoint(
    ckpt_path: Path,
    x_path: str | Path,
    x_enh_path: str | Path,
    device: torch.device | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    """Load checkpoint and return (heatmaps_dict, p_fake) for a single (X, enhance(X)) crop pair."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform, is_binary, _ = load_checkpoint_model(ckpt_path, device)
    x_img = Image.open(PROJECT_ROOT / Path(x_path)).convert("RGB")
    enh_img = Image.open(PROJECT_ROOT / Path(x_enh_path)).convert("RGB")
    x_t = transform(x_img).unsqueeze(0).to(device)
    enh_t = transform(enh_img).unsqueeze(0).to(device)
    return compute_gradcam_and_prob(model, x_t, enh_t, target_class=FAKE_IDX, is_binary=is_binary)


def overlay_cam(img_path: Path, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    bgr = cv2.imread(str(PROJECT_ROOT / img_path), cv2.IMREAD_COLOR)
    bgr = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0.0, 1.0)), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(bgr, 1.0 - alpha, heat, alpha, 0)
    return Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))


def save_gradcam_grid(title: str, rows: list[dict], out_path: Path) -> None:
    """Save 4-row x 5-col Grad-CAM grid with per-tile metadata and required footer caption."""
    tile = 224
    pad = 12
    header_h = 34
    lbl_h = 38
    footer_h = 28
    cols = 5  # X, enhance(X), A(X), C(X), C(enhance(X))

    w = pad + cols * (tile + pad)
    h = header_h + len(rows) * (tile + lbl_h + pad) + footer_h
    canvas = Image.new("RGB", (w, h), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=(235, 240, 250))

    for r_idx, row in enumerate(rows):
        y0 = header_h + r_idx * (tile + lbl_h + pad)
        video_name = Path(str(row["video"])).name
        tiles = [
            (Image.open(PROJECT_ROOT / row["x_path"]).convert("RGB").resize((tile, tile)),
             f"{video_name} | {row['split']} | {row['label']}", f"stream: X (input)"),
            (Image.open(PROJECT_ROOT / row["x_enh_path"]).convert("RGB").resize((tile, tile)),
             f"{video_name} | {row['split']} | {row['label']}", f"stream: enhance(X) (input)"),
            (overlay_cam(Path(row["x_path"]), row["cam_a_x"]),
             f"{video_name} | {row['split']} | {row['label']}", f"A | stream: X | P(FAKE)={row['p_a']:.3f}"),
            (overlay_cam(Path(row["x_path"]), row["cam_c_x"]),
             f"{video_name} | {row['split']} | {row['label']}", f"C | stream: X | P(FAKE)={row['p_c']:.3f}"),
            (overlay_cam(Path(row["x_enh_path"]), row["cam_c_enh"]),
             f"{video_name} | {row['split']} | {row['label']}", f"C | stream: enhance(X) | P(FAKE)={row['p_c']:.3f}"),
        ]
        for c_idx, (img, line1, line2) in enumerate(tiles):
            x0 = pad + c_idx * (tile + pad)
            canvas.paste(img, (x0, y0))
            draw.text((x0, y0 + tile + 3), line1, fill=(180, 220, 255))
            draw.text((x0, y0 + tile + 19), line2, fill=(230, 230, 230))

    draw.text((pad, h - footer_h + 4), "Shows where the model looked, not proof of manipulation.", fill=(255, 210, 140))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def save_sanity_sheet(rows: list[dict], out_path: Path) -> None:
    """Save 6-row side-by-side comparison of trained vs randomly initialized Grad-CAMs."""
    tile = 160
    pad = 10
    header_h = 30
    lbl_h = 22
    cols = 6  # A_trained(X), A_rand(X), C_trained(X), C_rand(X), C_trained(enh), C_rand(enh)
    headers = ["A trained (X)", "A random (X)", "C trained (X)", "C random (X)", "C trained (enh)", "C random (enh)"]

    w = pad + cols * (tile + pad)
    h = header_h + len(rows) * (tile + lbl_h + pad) + pad
    canvas = Image.new("RGB", (w, h), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    for c_idx, hdr in enumerate(headers):
        draw.text((pad + c_idx * (tile + pad), 8), hdr, fill=(220, 230, 245))

    for r_idx, r in enumerate(rows):
        y0 = header_h + r_idx * (tile + lbl_h + pad)
        imgs = [
            overlay_cam(Path(r["x_path"]), r["a_tr"]).resize((tile, tile)),
            overlay_cam(Path(r["x_path"]), r["a_rnd"]).resize((tile, tile)),
            overlay_cam(Path(r["x_path"]), r["cx_tr"]).resize((tile, tile)),
            overlay_cam(Path(r["x_path"]), r["cx_rnd"]).resize((tile, tile)),
            overlay_cam(Path(r["x_enh_path"]), r["ce_tr"]).resize((tile, tile)),
            overlay_cam(Path(r["x_enh_path"]), r["ce_rnd"]).resize((tile, tile)),
        ]
        lbls = [
            f"{r['crop_id']} ({r['label']})",
            f"rho={r['rho_a']:.3f}",
            f"C(X)",
            f"rho={r['rho_cx']:.3f}",
            f"C(enh)",
            f"rho={r['rho_ce']:.3f}",
        ]
        for c_idx, (im, txt) in enumerate(zip(imgs, lbls)):
            x0 = pad + c_idx * (tile + pad)
            canvas.paste(im, (x0, y0))
            draw.text((x0, y0 + tile + 3), txt, fill=(210, 215, 225))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def region_mass(cam: np.ndarray) -> tuple[float, float]:
    """Return (central_mass_fraction, border_mass_fraction) using central [56:168, 56:168] box."""
    total = float(cam.sum())
    if total <= 1e-12:
        return 0.0, 0.0
    central = float(cam[56:168, 56:168].sum())
    c_frac = central / total
    return c_frac, 1.0 - c_frac


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_a = Path("results/checkpoints/baseline/Model_A_X_seed0.pt")
    ckpt_c = Path("results/checkpoints/baseline/Model_C_both_seed0.pt")

    model_a, transform, _, _ = load_checkpoint_model(ckpt_a, device)
    model_c, _, _, _ = load_checkpoint_model(ckpt_c, device)

    torch.manual_seed(42)
    rand_a = DeepfakeClassifier(variant="A", num_classes=3).to(device).eval()
    rand_c = DeepfakeClassifier(variant="C", num_classes=3).to(device).eval()

    df = pd.read_csv("data/enhanced/dataset.csv")
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Step 3: Sanity check on 6 random test crops (2 per class, seed=42)
    sanity_df = pd.concat(
        [test_df[test_df["label"] == c].sample(n=2, random_state=42) for c in CLASSES],
        ignore_index=True,
    )
    sanity_rows = []
    rhos_a, rhos_cx, rhos_ce = [], [], []
    for r in sanity_df.itertuples(index=False):
        x_t = transform(Image.open(PROJECT_ROOT / r.x_path).convert("RGB")).unsqueeze(0).to(device)
        e_t = transform(Image.open(PROJECT_ROOT / r.x_enh_path).convert("RGB")).unsqueeze(0).to(device)
        ha_tr, _ = compute_gradcam_and_prob(model_a, x_t, e_t)
        ha_rnd, _ = compute_gradcam_and_prob(rand_a, x_t, e_t)
        hc_tr, _ = compute_gradcam_and_prob(model_c, x_t, e_t)
        hc_rnd, _ = compute_gradcam_and_prob(rand_c, x_t, e_t)

        rho_a = float(spearmanr(ha_tr["x"].ravel(), ha_rnd["x"].ravel()).statistic)
        rho_cx = float(spearmanr(hc_tr["x"].ravel(), hc_rnd["x"].ravel()).statistic)
        rho_ce = float(spearmanr(hc_tr["enh"].ravel(), hc_rnd["enh"].ravel()).statistic)
        rhos_a.append(rho_a)
        rhos_cx.append(rho_cx)
        rhos_ce.append(rho_ce)
        sanity_rows.append(
            {
                "crop_id": r.crop_id,
                "label": r.label,
                "x_path": r.x_path,
                "x_enh_path": r.x_enh_path,
                "a_tr": ha_tr["x"],
                "a_rnd": ha_rnd["x"],
                "cx_tr": hc_tr["x"],
                "cx_rnd": hc_rnd["x"],
                "ce_tr": hc_tr["enh"],
                "ce_rnd": hc_rnd["enh"],
                "rho_a": rho_a,
                "rho_cx": rho_cx,
                "rho_ce": rho_ce,
            }
        )
    save_sanity_sheet(sanity_rows, Path("results/gradcam_sanity_check.png"))
    print(
        f"Sanity check (6 crops, trained vs random weights) mean Spearman rho: "
        f"A(X)={np.mean(rhos_a):.4f}, C(X)={np.mean(rhos_cx):.4f}, C(enh)={np.mean(rhos_ce):.4f}"
    )

    # Step 4 & 5: Predict all test crops with seed-0 A and C
    preds_a, probs_a, preds_c, probs_c = [], [], [], []
    with torch.no_grad():
        for r in test_df.itertuples(index=False):
            x_t = transform(Image.open(PROJECT_ROOT / r.x_path).convert("RGB")).unsqueeze(0).to(device)
            e_t = transform(Image.open(PROJECT_ROOT / r.x_enh_path).convert("RGB")).unsqueeze(0).to(device)
            pa = torch.softmax(model_a(x_t, e_t)[0].float(), dim=0).cpu().numpy()
            pc = torch.softmax(model_c(x_t, e_t)[0].float(), dim=0).cpu().numpy()
            preds_a.append(CLASSES[int(pa.argmax())])
            probs_a.append(float(pa[FAKE_IDX]))
            preds_c.append(CLASSES[int(pc.argmax())])
            probs_c.append(float(pc[FAKE_IDX]))

    test_df["pred_a"] = preds_a
    test_df["p_a"] = probs_a
    test_df["pred_c"] = preds_c
    test_df["p_c"] = probs_c

    fake_ok = test_df[(test_df["label"] == "FAKE") & (test_df["pred_c"] == "FAKE")].sample(n=4, random_state=42)
    real_ok = test_df[(test_df["label"] == "REAL") & (test_df["pred_c"] != "FAKE")].sample(n=2, random_state=42)
    er_ok = test_df[(test_df["label"] == "ENHANCED-REAL") & (test_df["pred_c"] != "FAKE")].sample(n=2, random_state=42)
    genuine_ok = pd.concat([real_ok, er_ok], ignore_index=True)
    fp_er = test_df[(test_df["label"] == "ENHANCED-REAL") & (test_df["pred_c"] == "FAKE")].sample(n=4, random_state=42)

    groups = [
        ("Test Correct FAKE (seed 42)", fake_ok, Path("results/gradcam_video_correct_fake.png")),
        ("Test Correct Genuine: 2 REAL + 2 ENHANCED-REAL (seed 42)", genuine_ok, Path("results/gradcam_video_correct_genuine.png")),
        ("Test False Positives on ENHANCED-REAL (seed 42)", fp_er, Path("results/gradcam_video_fp_enhanced_real.png")),
    ]
    for title, sub_df, out_p in groups:
        grid_rows = []
        for r in sub_df.itertuples(index=False):
            x_t = transform(Image.open(PROJECT_ROOT / r.x_path).convert("RGB")).unsqueeze(0).to(device)
            e_t = transform(Image.open(PROJECT_ROOT / r.x_enh_path).convert("RGB")).unsqueeze(0).to(device)
            ha, pa = compute_gradcam_and_prob(model_a, x_t, e_t)
            hc, pc = compute_gradcam_and_prob(model_c, x_t, e_t)
            grid_rows.append(
                {
                    "video": r.video,
                    "split": r.split,
                    "label": r.label,
                    "x_path": r.x_path,
                    "x_enh_path": r.x_enh_path,
                    "cam_a_x": ha["x"],
                    "cam_c_x": hc["x"],
                    "cam_c_enh": hc["enh"],
                    "p_a": pa,
                    "p_c": pc,
                }
            )
        save_gradcam_grid(title, grid_rows, out_p)
        print(f"Saved {out_p}")

    # Step 5: Central [56:168, 56:168] vs border/hair heatmap mass for FPs vs correct genuine
    all_fp_er = test_df[(test_df["label"] == "ENHANCED-REAL") & (test_df["pred_c"] == "FAKE")]
    all_gen_ok = test_df[(test_df["label"].isin(["REAL", "ENHANCED-REAL"])) & (test_df["pred_c"] != "FAKE")]

    print("\n=== Step 5: Central [56:168, 56:168] vs Border Mass ===")
    for grp_name, gdf in [("FP_ENHANCED_REAL", all_fp_er), ("CORRECT_GENUINE", all_gen_ok)]:
        ca_list, ba_list, ccx_list, bcx_list, cce_list, bce_list = [], [], [], [], [], []
        for r in gdf.itertuples(index=False):
            x_t = transform(Image.open(PROJECT_ROOT / r.x_path).convert("RGB")).unsqueeze(0).to(device)
            e_t = transform(Image.open(PROJECT_ROOT / r.x_enh_path).convert("RGB")).unsqueeze(0).to(device)
            ha, _ = compute_gradcam_and_prob(model_a, x_t, e_t)
            hc, _ = compute_gradcam_and_prob(model_c, x_t, e_t)
            ca, ba = region_mass(ha["x"])
            ccx, bcx = region_mass(hc["x"])
            cce, bce = region_mass(hc["enh"])
            ca_list.append(ca)
            ba_list.append(ba)
            ccx_list.append(ccx)
            bcx_list.append(bcx)
            cce_list.append(cce)
            bce_list.append(bce)
        print(
            f"{grp_name} (n={len(gdf)}): "
            f"A(X) central={np.mean(ca_list):.4f} border={np.mean(ba_list):.4f} | "
            f"C(X) central={np.mean(ccx_list):.4f} border={np.mean(bcx_list):.4f} | "
            f"C(enh) central={np.mean(cce_list):.4f} border={np.mean(bce_list):.4f}"
        )


if __name__ == "__main__":
    main()
