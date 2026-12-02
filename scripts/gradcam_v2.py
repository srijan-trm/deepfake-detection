"""Grad-CAM explainability for v2 Model C (and Model A) on held-out test crops.

Hooks last conv layer (conv_head) on separate stream encoders encoder_d and encoder_e
for Model_C_resid, producing per-stream maps (d and e) and a fused overlay.
Saves 10 examples each (or 2 with --smoke) for TP, TN, FP, FN, and u=1 real FPs
into runs/v2/figs/, plus a trained-vs-random Spearman sanity check and region mass stats.

Usage:
  python -m scripts.gradcam_v2 --smoke
  python -m scripts.gradcam_v2 --n-examples 10
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy.stats import spearmanr

from src.data import PairedTransform
from src.eval_metrics import load_v2_checkpoint
from src.models import build_v2_model
from src.pairs import load_png_rgb


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _normalize_cam(cam: torch.Tensor) -> np.ndarray:
    cam_np = cam.detach().float().cpu().numpy()
    cam_np = cv2.resize(cam_np, (224, 224), interpolation=cv2.INTER_CUBIC)
    cmin, cmax = float(cam_np.min()), float(cam_np.max())
    if cmax > cmin + 1e-8:
        cam_np = (cam_np - cmin) / (cmax - cmin)
    else:
        cam_np = np.zeros_like(cam_np)
    return np.clip(cam_np, 0.0, 1.0).astype(np.float32)


def compute_v2_gradcam(
    model: torch.nn.Module,
    d_t: torch.Tensor,
    e_t: torch.Tensor,
    r_t: torch.Tensor | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    """Compute 224x224 Grad-CAM maps in [0, 1] for v2 Model A/B or Model C (d, e, fused)."""
    arch = getattr(model, "arch", "C")
    acts: dict[str, torch.Tensor] = {}
    grads: dict[str, torch.Tensor] = {}
    handles = []

    def _register(name: str, layer: torch.nn.Module) -> None:
        def fhook(_m, _inp, out):
            acts[name] = out

        def bhook(_m, _gin, gout):
            grads[name] = gout[0]

        handles.append(layer.register_forward_hook(fhook))
        handles.append(layer.register_full_backward_hook(bhook))

    if arch in ("A", "B"):
        _register(model.stream, model.encoder.conv_head)
    else:
        _register("d", model.encoder_d.conv_head)
        _register("e", model.encoder_e.conv_head)

    try:
        model.zero_grad(set_to_none=True)
        out = model(d_t, e_t, r_t)
        logit = out["logit"][0, 0]
        p_fake = float(torch.sigmoid(logit.detach()).item())
        logit.backward()

        maps: dict[str, np.ndarray] = {}
        for name, a in acts.items():
            g = grads[name][0]
            a0 = a[0]
            weights = g.mean(dim=(1, 2), keepdim=True)
            cam = F.relu((weights * a0).sum(dim=0))
            maps[name] = _normalize_cam(cam)

        if "d" in maps and "e" in maps:
            # Fused map normalized from raw weighted sum of d and e CAMs
            fused = 0.5 * maps["d"] + 0.5 * maps["e"]
            fmin, fmax = float(fused.min()), float(fused.max())
            if fmax > fmin + 1e-8:
                fused = (fused - fmin) / (fmax - fmin)
            maps["fused"] = np.clip(fused, 0.0, 1.0).astype(np.float32)

        return maps, p_fake
    finally:
        for h in handles:
            h.remove()


def overlay_cam_rgb(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0.0, 1.0)), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(bgr, 1.0 - alpha, heat, alpha, 0)
    return Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB), mode="RGB")


def region_mass(cam: np.ndarray) -> tuple[float, float]:
    """Return (central_mass [56:168, 56:168], border_mass)."""
    total = float(cam.sum())
    if total <= 1e-12:
        return 0.0, 0.0
    central = float(cam[56:168, 56:168].sum())
    return central / total, 1.0 - (central / total)


def select_diverse_examples(sub_df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Select up to n rows, prioritizing distinct videos first."""
    if len(sub_df) <= n:
        return sub_df.reset_index(drop=True)
    shuffled = sub_df.sample(frac=1.0, random_state=seed)
    first_per_vid = shuffled.groupby("video_id", sort=False).head(1)
    if len(first_per_vid) >= n:
        return first_per_vid.head(n).reset_index(drop=True)
    rest = shuffled.drop(index=first_per_vid.index)
    return pd.concat([first_per_vid, rest.head(n - len(first_per_vid))], ignore_index=True)


def render_category_grid(title: str, rows: list[dict], out_path: Path) -> None:
    """Render N rows x 6 cols: (d | e | A(d) | C(d) | C(e) | C fused)."""
    tile = 192
    pad = 8
    header_h = 34
    lbl_h = 34
    footer_h = 26
    cols = 6

    w = pad + cols * (tile + pad)
    h = header_h + max(1, len(rows)) * (tile + lbl_h + pad) + footer_h
    canvas = Image.new("RGB", (w, h), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=(235, 240, 250))

    col_names = ["Input d", "Input e=E(d)", "Model A (d)", "C stream d", "C stream e", "C fused overlay"]
    for c_i, cname in enumerate(col_names):
        draw.text((pad + c_i * (tile + pad), 20), cname, fill=(175, 210, 245))

    for r_i, item in enumerate(rows):
        y0 = header_h + pad + r_i * (tile + lbl_h + pad)
        imgs = [
            Image.fromarray(item["d_rgb"], mode="RGB").resize((tile, tile)),
            Image.fromarray(item["e_rgb"], mode="RGB").resize((tile, tile)),
            overlay_cam_rgb(item["d_rgb"], item["cam_a"]).resize((tile, tile)),
            overlay_cam_rgb(item["d_rgb"], item["cam_cd"]).resize((tile, tile)),
            overlay_cam_rgb(item["e_rgb"], item["cam_ce"]).resize((tile, tile)),
            overlay_cam_rgb(item["d_rgb"], item["cam_cf"]).resize((tile, tile)),
        ]
        meta_line = f"{item['video_id']} c{item['crop_idx']} | {item['class3']} (u={item['u']})"
        prob_line = f"P_A={item['p_a']:.3f} | P_C={item['p_c']:.3f} (seed0: A={item['p_a0']:.3f}, C={item['p_c0']:.3f})"
        for c_i, im in enumerate(imgs):
            x0 = pad + c_i * (tile + pad)
            canvas.paste(im, (x0, y0))
        draw.text((pad, y0 + tile + 2), meta_line, fill=(180, 225, 255))
        draw.text((pad, y0 + tile + 16), prob_line, fill=(230, 230, 230))

    draw.text(
        (pad, h - footer_h + 5),
        "Grad-CAM shows where the model looked, not forensic proof of manipulation.",
        fill=(255, 210, 140),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def render_sanity_grid(rows: list[dict], out_path: Path) -> None:
    """Render trained vs random-weight Grad-CAM sanity comparison."""
    tile = 160
    pad = 8
    header_h = 30
    lbl_h = 22
    cols = 6
    headers = ["A trained (d)", "A random (d)", "C trained (d)", "C random (d)", "C trained (e)", "C random (e)"]

    w = pad + cols * (tile + pad)
    h = header_h + len(rows) * (tile + lbl_h + pad) + pad
    canvas = Image.new("RGB", (w, h), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    for c_i, hdr in enumerate(headers):
        draw.text((pad + c_i * (tile + pad), 8), hdr, fill=(215, 230, 245))

    for r_i, item in enumerate(rows):
        y0 = header_h + r_i * (tile + lbl_h + pad)
        imgs = [
            overlay_cam_rgb(item["d_rgb"], item["a_tr"]).resize((tile, tile)),
            overlay_cam_rgb(item["d_rgb"], item["a_rnd"]).resize((tile, tile)),
            overlay_cam_rgb(item["d_rgb"], item["cd_tr"]).resize((tile, tile)),
            overlay_cam_rgb(item["d_rgb"], item["cd_rnd"]).resize((tile, tile)),
            overlay_cam_rgb(item["e_rgb"], item["ce_tr"]).resize((tile, tile)),
            overlay_cam_rgb(item["e_rgb"], item["ce_rnd"]).resize((tile, tile)),
        ]
        lbls = [
            f"{item['video_id']} ({item['class3']})",
            f"rho={item['rho_a']:.3f}",
            "C(d)",
            f"rho={item['rho_cd']:.3f}",
            "C(e)",
            f"rho={item['rho_ce']:.3f}",
        ]
        for c_i, (im, txt) in enumerate(zip(imgs, lbls)):
            x0 = pad + c_i * (tile + pad)
            canvas.paste(im, (x0, y0))
            draw.text((x0, y0 + tile + 3), txt, fill=(220, 225, 235))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate v2 Grad-CAM figures and stats on held-out test crops.")
    ap.add_argument("--runs-dir", type=Path, default=None)
    ap.add_argument("--n-examples", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    runs_dir = args.runs_dir or (Path("runs/v2/smoke") if args.smoke else Path("runs/v2"))
    n_ex = 2 if args.smoke else args.n_examples
    figs_dir = runs_dir / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    eval_cfg = json.loads((runs_dir / "eval_config.json").read_text(encoding="utf-8"))
    preds_df = pd.read_csv(runs_dir / "final" / "test_crop_predictions.csv")

    c_fam = next(k for k in eval_cfg["families"] if k.startswith("Model_C"))
    ckpt_a = Path(eval_cfg["families"]["Model_A"][0])
    ckpt_c = Path(eval_cfg["families"][c_fam][0])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_a, _ = load_v2_checkpoint(ckpt_a, device)
    model_c, cfg_c = load_v2_checkpoint(ckpt_c, device)
    inc_res_c = bool(cfg_c.get("include_residual", False))

    torch.manual_seed(42)
    rand_a = build_v2_model("A", pretrained=False).to(device=device, memory_format=torch.channels_last).eval()
    rand_c = build_v2_model(
        "C",
        fusion=cfg_c.get("fusion", "resid"),
        pretrained=False,
        share_encoder=bool(cfg_c.get("share_encoder", False)),
    ).to(device=device, memory_format=torch.channels_last).eval()

    tf = PairedTransform(is_train=False)

    def _to_tensors(d_rgb: np.ndarray, e_rgb: np.ndarray, need_r: bool):
        d_t, e_t, r_t = tf(d_rgb, e_rgb, include_residual=need_r)
        d_b = d_t.unsqueeze(0).to(device, memory_format=torch.channels_last)
        e_b = e_t.unsqueeze(0).to(device, memory_format=torch.channels_last)
        r_b = r_t.unsqueeze(0).to(device, memory_format=torch.channels_last) if r_t is not None else None
        return d_b, e_b, r_b

    # 1. Sanity check: trained vs random weights (2 per class3 = 6 crops)
    sanity_parts = []
    for c3 in ("REAL", "ENHANCED-REAL", "FAKE"):
        sub = preds_df[preds_df["class3"] == c3]
        if len(sub) > 0:
            sanity_parts.append(sub.sample(n=min(2, len(sub)), random_state=42))
    sanity_df = pd.concat(sanity_parts, ignore_index=True)

    sanity_rows = []
    rhos_a, rhos_cd, rhos_ce = [], [], []
    for r in sanity_df.itertuples(index=False):
        d_rgb = load_png_rgb(PROJECT_ROOT / str(r.path_d))
        e_rgb = load_png_rgb(PROJECT_ROOT / str(r.path_e))
        d_b, e_b, r_b = _to_tensors(d_rgb, e_rgb, need_r=inc_res_c)

        ma_tr, _ = compute_v2_gradcam(model_a, d_b, e_b, None)
        ma_rnd, _ = compute_v2_gradcam(rand_a, d_b, e_b, None)
        mc_tr, _ = compute_v2_gradcam(model_c, d_b, e_b, r_b)
        mc_rnd, _ = compute_v2_gradcam(rand_c, d_b, e_b, r_b)

        rho_a = float(spearmanr(ma_tr["d"].ravel(), ma_rnd["d"].ravel()).statistic)
        rho_cd = float(spearmanr(mc_tr["d"].ravel(), mc_rnd["d"].ravel()).statistic)
        rho_ce = float(spearmanr(mc_tr["e"].ravel(), mc_rnd["e"].ravel()).statistic)
        rhos_a.append(rho_a)
        rhos_cd.append(rho_cd)
        rhos_ce.append(rho_ce)
        sanity_rows.append(
            {
                "video_id": str(r.video_id),
                "class3": str(r.class3),
                "d_rgb": d_rgb,
                "e_rgb": e_rgb,
                "a_tr": ma_tr["d"],
                "a_rnd": ma_rnd["d"],
                "cd_tr": mc_tr["d"],
                "cd_rnd": mc_rnd["d"],
                "ce_tr": mc_tr["e"],
                "ce_rnd": mc_rnd["e"],
                "rho_a": rho_a,
                "rho_cd": rho_cd,
                "rho_ce": rho_ce,
            }
        )
    render_sanity_grid(sanity_rows, figs_dir / "gradcam_sanity_check.png")

    # 2. Category grids for Model C predictions
    y = preds_df["y"]
    pred_c = preds_df[f"{c_fam}_pred"]
    categories = [
        ("TP", f"Test TP ({c_fam}, n={n_ex})", preds_df[(y == 1) & (pred_c == 1)], figs_dir / "gradcam_TP.png"),
        ("TN", f"Test TN ({c_fam}, n={n_ex})", preds_df[(y == 0) & (pred_c == 0)], figs_dir / "gradcam_TN.png"),
        ("FP", f"Test FP ({c_fam}, n={n_ex})", preds_df[(y == 0) & (pred_c == 1)], figs_dir / "gradcam_FP.png"),
        ("FN", f"Test FN ({c_fam}, n={n_ex})", preds_df[(y == 1) & (pred_c == 0)], figs_dir / "gradcam_FN.png"),
        ("FP_u1_real", f"Test FP on u=1 REAL ({c_fam}, n={n_ex})", preds_df[(y == 0) & (preds_df["u"] == 1) & (pred_c == 1)], figs_dir / "gradcam_FP_u1_real.png"),
    ]

    cat_stats: dict[str, Any] = {}
    for cat_key, title, sub_df, out_p in categories:
        sel = select_diverse_examples(sub_df, n=n_ex, seed=42)
        rows = []
        ca_c, cd_c, ce_c, cf_c = [], [], [], []
        for r in sel.itertuples(index=False):
            d_rgb = load_png_rgb(PROJECT_ROOT / str(r.path_d))
            e_rgb = load_png_rgb(PROJECT_ROOT / str(r.path_e))
            d_b, e_b, r_b = _to_tensors(d_rgb, e_rgb, need_r=inc_res_c)

            ma, pa0 = compute_v2_gradcam(model_a, d_b, e_b, None)
            mc, pc0 = compute_v2_gradcam(model_c, d_b, e_b, r_b)

            ca_c.append(region_mass(ma["d"])[0])
            cd_c.append(region_mass(mc["d"])[0])
            ce_c.append(region_mass(mc["e"])[0])
            cf_c.append(region_mass(mc["fused"])[0])

            rows.append(
                {
                    "video_id": str(r.video_id),
                    "crop_idx": int(r.crop_idx),
                    "class3": str(r.class3),
                    "u": int(r.u),
                    "d_rgb": d_rgb,
                    "e_rgb": e_rgb,
                    "cam_a": ma["d"],
                    "cam_cd": mc["d"],
                    "cam_ce": mc["e"],
                    "cam_cf": mc["fused"],
                    "p_a": float(getattr(r, "Model_A_prob")),
                    "p_c": float(getattr(r, f"{c_fam}_prob")),
                    "p_a0": pa0,
                    "p_c0": pc0,
                }
            )
        render_category_grid(title, rows, out_p)
        cat_stats[cat_key] = {
            "total_in_test": int(len(sub_df)),
            "rendered": int(len(rows)),
            "fig_path": out_p.as_posix(),
            "mean_central_mass": {
                "A_d": round(float(np.mean(ca_c)), 4) if ca_c else None,
                "C_d": round(float(np.mean(cd_c)), 4) if cd_c else None,
                "C_e": round(float(np.mean(ce_c)), 4) if ce_c else None,
                "C_fused": round(float(np.mean(cf_c)), 4) if cf_c else None,
            },
        }
        LOGGER.info("Saved %s (%d examples)", out_p, len(rows))

    stats_out = {
        "c_family": c_fam,
        "sanity_spearman_trained_vs_random": {
            "A_d": round(float(np.mean(rhos_a)), 4),
            "C_d": round(float(np.mean(rhos_cd)), 4),
            "C_e": round(float(np.mean(rhos_ce)), 4),
        },
        "categories": cat_stats,
    }
    (runs_dir / "gradcam_stats.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    LOGGER.info("Grad-CAM stats: %s", json.dumps(stats_out))


if __name__ == "__main__":
    main()
