"""Video deepfake detection serving pipeline matching training preprocessing.

Reuses existing project functions directly from:
  - src.data.extract_faces
  - src.image_pipeline.degrade
  - src.enhance.degrade_and_enhance
  - src.explain.gradcam
"""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
import yaml
from facexlib.detection import init_detection_model
from gfpgan import GFPGANer
from PIL import Image

from src.data.extract_faces import (
    crop_with_margin,
    get_total_frames,
    read_frames_at_indices,
    sample_frame_indices,
    select_largest_face,
)
from src.enhance.degrade_and_enhance import DEG_PARAMS, GFPGAN_WEIGHT, enhance_unaligned_face
from src.explain.gradcam import compute_gradcam_and_prob, load_checkpoint_model
from src.image_pipeline.config import GFPGAN_MODEL_PATH, PROJECT_ROOT
from src.image_pipeline.degrade import degrade
from src.train.train_and_eval_video import FAKE_IDX


APP_CONFIG_PATH = PROJECT_ROOT / "configs" / "app.yaml"


class PipelineError(RuntimeError):
    """Typed user-facing error for video validation and processing failures."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def load_app_config(config_path: Path = APP_CONFIG_PATH) -> dict:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def _jpeg_roundtrip(img_bgr: np.ndarray, quality: int | None = None) -> np.ndarray:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if quality is not None else []
    ok, buf = cv2.imencode(".jpg", img_bgr, params)
    if not ok:
        raise RuntimeError("Failed to encode JPEG buffer")
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("Failed to decode JPEG buffer")
    return decoded


def _bgr_to_pil(img_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def _overlay_bgr_cam(img_bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    bgr = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_AREA)
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0.0, 1.0)), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(bgr, 1.0 - alpha, heat, alpha, 0)
    return Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class PipelineContext:
    """Holds pre-loaded detector, GFPGAN restorer, and 3-seed model ensembles."""

    config: dict
    device: torch.device
    detector: object
    restorer: GFPGANer
    ensembles: dict[str, list[tuple[torch.nn.Module, object, bool]]] = field(default_factory=dict)

    @classmethod
    def create(cls, config_path: Path = APP_CONFIG_PATH, device: torch.device | None = None) -> "PipelineContext":
        cfg = load_app_config(config_path)
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        prep = cfg["preprocessing"]
        detector = init_detection_model(prep["face_detector"], half=False, device=str(device))
        restorer = GFPGANer(
            model_path=str(GFPGAN_MODEL_PATH),
            upscale=int(prep["gfpgan"]["upscale"]),
            arch=str(prep["gfpgan"]["arch"]),
            channel_multiplier=int(prep["gfpgan"]["channel_multiplier"]),
            bg_upsampler=None,
            device=device,
        )

        ensembles: dict[str, list[tuple[torch.nn.Module, object, bool]]] = {}
        for key, mcfg in cfg["models"].items():
            ensembles[key] = [
                load_checkpoint_model(PROJECT_ROOT / Path(ckpt_rel), device)[:3]
                for ckpt_rel in mcfg["checkpoints"]
            ]
        return cls(config=cfg, device=device, detector=detector, restorer=restorer, ensembles=ensembles)


_DEFAULT_CTX: PipelineContext | None = None


def get_default_context() -> PipelineContext:
    global _DEFAULT_CTX
    if _DEFAULT_CTX is None:
        _DEFAULT_CTX = PipelineContext.create()
    return _DEFAULT_CTX


def _score_pairs(
    ensemble: list[tuple[torch.nn.Module, object, bool]],
    pairs_bgr: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
) -> list[float]:
    """Return 3-seed ensemble P(FAKE) for each (X_bgr, enhX_bgr) pair."""
    if not pairs_bgr:
        return []
    seed_probs = []
    for model, transform, is_binary in ensemble:
        xs = torch.stack([transform(_bgr_to_pil(x)) for x, _ in pairs_bgr]).to(device)
        es = torch.stack([transform(_bgr_to_pil(e)) for _, e in pairs_bgr]).to(device)
        with torch.no_grad():
            logits = model(xs, es)
            if is_binary:
                pf = torch.sigmoid(logits.float().squeeze(1)).cpu().numpy()
            else:
                pf = torch.softmax(logits.float(), dim=1)[:, FAKE_IDX].cpu().numpy()
        seed_probs.append(pf)
    mean_pf = np.mean(seed_probs, axis=0)
    return [float(v) for v in mean_pf]


def analyse(
    video_path: str | Path,
    model_choice: str = "A",
    enhancement_check: bool = False,
    ctx: PipelineContext | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict:
    """Run full video deepfake analysis pipeline on a raw video file."""
    t_start = time.time()
    if ctx is None:
        ctx = get_default_context()

    cfg = ctx.config
    prep = cfg["preprocessing"]
    if model_choice not in ctx.ensembles:
        raise PipelineError("invalid_model", f"Unknown model_choice: {model_choice}")

    vpath = Path(video_path)
    if not vpath.is_file():
        raise PipelineError("missing_file", f"Video file not found: {vpath}")

    def report(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    notices: list[str] = []
    timings: dict[str, float] = {}

    try:
        # Stage 1: Frame sampling
        report(10, "Sampling frames...")
        t0 = time.time()
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            cap.release()
            raise PipelineError("too_short", "Could not open video file.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if total_frames <= 0:
            total_frames = get_total_frames(vpath)
        if total_frames <= 0:
            raise PipelineError("too_short", "Video is empty or unreadable.")
        duration = total_frames / fps if fps > 0 else 0.0
        max_dur = float(cfg["limits"]["max_duration_sec"])
        if duration > max_dur:
            raise PipelineError("too_long", f"Video duration ({duration:.1f}s) exceeds {max_dur:.0f}s limit.")

        indices = sample_frame_indices(total_frames, int(prep["num_frames"]))
        frames = read_frames_at_indices(vpath, indices)
        if not frames:
            raise PipelineError("too_short", "Failed to decode frames from video.")
        timings["frame_sampling"] = round(time.time() - t0, 3)

        # Stage 2: Face detection & cropping (exact extract_faces.py settings)
        report(30, "Detecting faces...")
        t0 = time.time()
        crops: list[tuple[int, int, np.ndarray]] = []
        several_faces = False
        conf = float(prep["face_conf"])
        margin = float(prep["crop_margin"])
        size = int(prep["crop_size"])
        quality = int(prep["crop_jpeg_quality"])

        for k, frame_idx in enumerate(indices):
            frame = frames.get(frame_idx)
            if frame is None:
                continue
            with torch.no_grad():
                bboxes = ctx.detector.detect_faces(frame, conf)
            if bboxes is not None and len(bboxes) > 1:
                several_faces = True
            best_box = select_largest_face(bboxes)
            if best_box is None:
                continue
            crop = crop_with_margin(frame, best_box, margin, size)
            if crop is None:
                continue
            crops.append((k, frame_idx, _jpeg_roundtrip(crop, quality=quality)))

        if not crops:
            raise PipelineError("no_face", "No face found in any of the sampled frames.")
        if several_faces:
            notices.append("Several faces detected in at least one frame; largest face was used.")
        timings["face_detection"] = round(time.time() - t0, 3)

        # Stage 3: Mild degradation + GFPGAN enhancement (variant e)
        report(55, "Degrading and enhancing crops...")
        t0 = time.time()
        deg_enh_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        enh_enh2_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for _, _, src_crop in crops:
            deg_img = _jpeg_roundtrip(degrade(src_crop, **DEG_PARAMS))
            enh_raw, _ = enhance_unaligned_face(ctx.restorer, deg_img, weight=GFPGAN_WEIGHT)
            enh_img = _jpeg_roundtrip(enh_raw)
            deg_enh_pairs.append((deg_img, enh_img))
            if enhancement_check:
                enh2_raw, _ = enhance_unaligned_face(ctx.restorer, enh_img, weight=GFPGAN_WEIGHT)
                enh2_img = _jpeg_roundtrip(enh2_raw)
                enh_enh2_pairs.append((enh_img, enh2_img))
        timings["degrade_and_enhance"] = round(time.time() - t0, 3)

        # Stage 4: 3-seed ensemble inference
        report(80, "Scoring frames...")
        t0 = time.time()
        ensemble = ctx.ensembles[model_choice]
        frame_scores = _score_pairs(ensemble, deg_enh_pairs, ctx.device)
        threshold = float(cfg["models"][model_choice]["video_threshold_10pct_fpr"])
        video_score = float(np.mean(frame_scores))
        verdict = "FAKE" if video_score >= threshold else "GENUINE"

        enh_check_out = None
        if enhancement_check:
            enh_scores = _score_pairs(ensemble, enh_enh2_pairs, ctx.device)
            enh_video_score = float(np.mean(enh_scores))
            enh_check_out = {
                "score": round(enh_video_score, 6),
                "verdict": "FAKE" if enh_video_score >= threshold else "GENUINE",
                "per_frame_scores": [round(s, 6) for s in enh_scores],
            }
        timings["inference"] = round(time.time() - t0, 3)

        # Stage 5: Grad-CAM on top 3 most suspicious frames (using seed-0 checkpoint)
        report(92, "Computing Grad-CAM...")
        t0 = time.time()
        top_order = np.argsort(frame_scores)[::-1][:3]
        gcam_model, gcam_tf, gcam_is_bin = ensemble[0]
        top3_gradcam = []
        for idx_i in top_order:
            k, fidx, _ = crops[int(idx_i)]
            x_bgr, e_bgr = deg_enh_pairs[int(idx_i)]
            x_t = gcam_tf(_bgr_to_pil(x_bgr)).unsqueeze(0).to(ctx.device)
            e_t = gcam_tf(_bgr_to_pil(e_bgr)).unsqueeze(0).to(ctx.device)
            heatmaps, _ = compute_gradcam_and_prob(gcam_model, x_t, e_t, target_class=FAKE_IDX, is_binary=gcam_is_bin)
            item = {
                "k": k,
                "frame_idx": fidx,
                "p_fake": round(frame_scores[int(idx_i)], 6),
                "x_b64": _pil_to_b64(_bgr_to_pil(x_bgr)),
                "cam_x_b64": _pil_to_b64(_overlay_bgr_cam(x_bgr, heatmaps["x"])),
            }
            if "enh" in heatmaps:
                item["enh_b64"] = _pil_to_b64(_bgr_to_pil(e_bgr))
                item["cam_enh_b64"] = _pil_to_b64(_overlay_bgr_cam(e_bgr, heatmaps["enh"]))
            top3_gradcam.append(item)
        timings["gradcam"] = round(time.time() - t0, 3)
        timings["total"] = round(time.time() - t_start, 3)
        report(100, "Done.")

        per_frame = []
        for idx_i, ((k, fidx, _), sc) in enumerate(zip(crops, frame_scores)):
            rec = {"k": k, "frame_idx": fidx, "p_fake": round(sc, 6)}
            if enh_check_out is not None:
                rec["p_fake_enhanced_path"] = enh_check_out["per_frame_scores"][idx_i]
            per_frame.append(rec)

        return {
            "model_choice": model_choice,
            "score": round(video_score, 6),
            "threshold": round(threshold, 6),
            "verdict": verdict,
            "num_frames_scored": len(crops),
            "per_frame_scores": per_frame,
            "top3_gradcam": top3_gradcam,
            "enhancement_check": enh_check_out,
            "stage_timings_sec": timings,
            "notices": notices,
        }
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise PipelineError("gpu_oom", "GPU out of memory while processing video.") from exc
