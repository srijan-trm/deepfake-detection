"""v2 Video Inference & Grad-CAM Serving Pipeline.

Imports cropping, degradation/enhancement, transforms, model loading, and Grad-CAM
directly from src/pairs.py, src/data.py, src/eval_metrics.py, and scripts/gradcam_v2.py.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from facexlib.detection import init_detection_model
from PIL import Image

from scripts.gradcam_v2 import compute_v2_gradcam, overlay_cam_rgb
from src.data import PairedTransform
from src.eval_metrics import load_v2_checkpoint, sigmoid_np
from src.pairs import build_pair, create_gfpgan_restorer, extract_crops_from_video, make_sample_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GFPGAN_WEIGHTS = PROJECT_ROOT / "weights" / "GFPGANv1.4.pth"
EVAL_CONFIG_PATH = PROJECT_ROOT / "runs" / "v2" / "eval_config.json"


class AppV2Error(RuntimeError):
    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _file_sha256_prefix(path: Path, n_chars: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:n_chars]


def _seed_torch(seed: int, device: torch.device) -> None:
    """Seed PyTorch RNGs deterministically (stabilizes GFPGAN randomize_noise=True)."""
    s = int(seed) & 0xFFFFFFFF
    torch.manual_seed(s)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _rgb_to_b64(img_rgb: np.ndarray) -> str:
    return _pil_to_b64(Image.fromarray(img_rgb, mode="RGB"))


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class V2AppContext:
    device: torch.device
    detector: Any
    restorer: Any
    eval_config: dict[str, Any]
    ensembles: dict[str, list[tuple[torch.nn.Module, dict[str, Any]]]]
    transform: PairedTransform

    @classmethod
    def create(
        cls,
        eval_config_path: Path = EVAL_CONFIG_PATH,
        device: torch.device | None = None,
    ) -> "V2AppContext":
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = json.loads(eval_config_path.read_text(encoding="utf-8"))

        detector = init_detection_model("retinaface_resnet50", half=False, device=str(device))
        restorer = create_gfpgan_restorer(GFPGAN_WEIGHTS, device=device)

        ensembles: dict[str, list[tuple[torch.nn.Module, dict[str, Any]]]] = {}
        for fam, ckpts in cfg["families"].items():
            if fam == "Model_B":
                continue  # App serves C_resid (default), A_b2, and A
            loaded = []
            for p in ckpts:
                m, mcfg = load_v2_checkpoint(PROJECT_ROOT / p, device)
                loaded.append((m, mcfg))
            ensembles[fam] = loaded

        return cls(
            device=device,
            detector=detector,
            restorer=restorer,
            eval_config=cfg,
            ensembles=ensembles,
            transform=PairedTransform(is_train=False),
        )


def analyze_video_v2(
    video_path: Path,
    ctx: V2AppContext,
    model_choice: str = "Model_C_resid",
    num_crops: int = 8,
) -> dict[str, Any]:
    """Run v2 video screening: 8 crops -> pairs.py(severity='none') -> 3-seed ensemble -> Grad-CAM."""
    t0 = time.perf_counter()
    if model_choice not in ctx.ensembles:
        raise AppV2Error("invalid_model", f"Unknown model_choice '{model_choice}'. Available: {list(ctx.ensembles.keys())}", 400)

    crops = extract_crops_from_video(video_path, ctx.detector, num_crops=num_crops)
    if not crops:
        raise AppV2Error("no_face", "No face detected in any sampled frame of the uploaded video.", 422)

    warnings: list[str] = []
    if any(c.get("num_faces", 0) > 1 for c in crops):
        warnings.append("Multiple faces detected in at least one frame; largest face was analyzed.")
    if len(crops) < num_crops:
        warnings.append(f"Face detected in {len(crops)} of {num_crops} sampled frames.")

    video_key = f"app_{_file_sha256_prefix(video_path)}"
    valid_pairs = []
    enh_failures = 0
    for c in crops:
        crop_idx = int(c["crop_idx"])
        crop_seed = make_sample_seed(video_key, crop_idx, "app_none")
        _seed_torch(crop_seed, ctx.device)
        res = build_pair(
            x_rgb=c["x_rgb"],
            video_id=video_key,
            crop_idx=crop_idx,
            variant="app_none",
            severity="none",
            u=0,
            restorer=ctx.restorer,
            use_fp16=(ctx.device.type == "cuda"),
            compute_enh2=False,
        )
        if not res["enh_ok"] or res["d_rgb"] is None or res["e_rgb"] is None:
            enh_failures += 1
            continue
        valid_pairs.append((c, res))

    fail_rate = enh_failures / max(1, len(crops))
    if enh_failures > 0:
        warnings.append(f"GFPGAN failed on {enh_failures}/{len(crops)} detected faces (those crops were dropped).")
    if fail_rate > 0.25:
        warnings.append(f"High enhancer failure rate ({fail_rate*100:.0f}%); results may be less reliable.")
    if not valid_pairs:
        raise AppV2Error("enhancer_failed", "Enhancement failed on all detected face crops (no face aligned by GFPGAN).", 422)

    ensemble = ctx.ensembles[model_choice]
    need_r = any(bool(mcfg.get("include_residual", False)) for _, mcfg in ensemble)

    d_list, e_list, r_list = [], [], []
    for _, res in valid_pairs:
        dt, et, rt = ctx.transform(res["d_rgb"], res["e_rgb"], include_residual=need_r)
        d_list.append(dt)
        e_list.append(et)
        if rt is not None:
            r_list.append(rt)

    d_batch = torch.stack(d_list).to(ctx.device, memory_format=torch.channels_last)
    e_batch = torch.stack(e_list).to(ctx.device, memory_format=torch.channels_last)
    r_batch = torch.stack(r_list).to(ctx.device, memory_format=torch.channels_last) if r_list else None

    use_amp = ctx.device.type == "cuda"
    seed_logits = []
    with torch.no_grad():
        for model, _ in ensemble:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(d_batch, e_batch, r_batch)
            seed_logits.append(out["logit"].squeeze(1).float().cpu().numpy())

    mean_crop_logits = np.mean(seed_logits, axis=0)
    crop_probs = sigmoid_np(mean_crop_logits)

    agg_rule = ctx.eval_config.get("chosen_agg", "top4_mean")
    if agg_rule == "top4_mean":
        k = min(4, len(mean_crop_logits))
        top_idx = set(np.argsort(mean_crop_logits)[-k:].tolist())
        video_logit = float(np.mean(np.sort(mean_crop_logits)[-k:]))
    else:
        top_idx = set(range(len(mean_crop_logits)))
        video_logit = float(np.mean(mean_crop_logits))

    p_fake_video = float(sigmoid_np(np.array([video_logit]))[0])
    threshold = float(ctx.eval_config["thresholds"][model_choice])
    verdict = "FAKE" if p_fake_video >= threshold else "GENUINE"

    # Compute Grad-CAM using seed-0 checkpoint of chosen model
    gcam_model, gcam_cfg = ensemble[0]
    gcam_need_r = bool(gcam_cfg.get("include_residual", False))
    per_crop_out = []
    for i, (c, res) in enumerate(valid_pairs):
        d1 = d_batch[i : i + 1]
        e1 = e_batch[i : i + 1]
        r1 = r_batch[i : i + 1] if (gcam_need_r and r_batch is not None) else None
        maps, _ = compute_v2_gradcam(gcam_model, d1, e1, r1)

        d_rgb = res["d_rgb"]
        e_rgb = res["e_rgb"]
        item: dict[str, Any] = {
            "crop_idx": int(c["crop_idx"]),
            "frame_idx": int(c["frame_idx"]),
            "p_fake": round(float(crop_probs[i]), 6),
            "in_top4": i in top_idx,
            "psnr_d_e": res["psnr_d_e"],
            "ssim_d_e": res["ssim_d_e"],
            "d_b64": _rgb_to_b64(d_rgb),
            "e_b64": _rgb_to_b64(e_rgb),
            "cam_d_b64": _pil_to_b64(overlay_cam_rgb(d_rgb, maps["d"])),
        }
        if "e" in maps:
            item["cam_e_b64"] = _pil_to_b64(overlay_cam_rgb(e_rgb, maps["e"]))
        if "fused" in maps:
            item["cam_fused_b64"] = _pil_to_b64(overlay_cam_rgb(d_rgb, maps["fused"]))
        per_crop_out.append(item)

    elapsed = time.perf_counter() - t0
    return {
        "model_choice": model_choice,
        "n_seeds": len(ensemble),
        "verdict": verdict,
        "p_fake": round(p_fake_video, 6),
        "threshold": round(threshold, 6),
        "aggregation": agg_rule,
        "num_crops_sampled": num_crops,
        "num_crops_detected": len(crops),
        "num_crops_scored": len(valid_pairs),
        "enh_failure_count": enh_failures,
        "enh_failure_rate": round(fail_rate, 4),
        "per_crop": per_crop_out,
        "warnings": warnings,
        "elapsed_sec": round(elapsed, 2),
        "disclaimer": (
            "Model probability trained on FaceForensics++ (c23, Deepfakes only) — "
            "this is a screening aid, not forensic proof of manipulation."
        ),
    }
