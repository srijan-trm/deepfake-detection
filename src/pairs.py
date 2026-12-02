"""Single source of truth for v2 face cropping, degradation D, enhancement E/U, and pair building.

All preprocessing, cache generation, training, evaluation, Grad-CAM, and app inference
must import from this module.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


LOGGER = logging.getLogger(__name__)

CROP_SIZE = 224
CROP_MARGIN = 1.3
GFPGAN_ALIGNED_SIZE = 512
DEFAULT_E_WEIGHT = 0.3  # Nominal API arg; GFPGANv1.4 (GFPGANv1Clean) uses default full-strength restoration (weight is ignored by v1.4)

# Exact parameters of old "variant e" (from src/enhance/degrade_and_enhance.py & SPEC.md)
VARIANT_E_MILD_PARAMS = {
    "blur_ksize": [3, 3],
    "blur_sigma": 0.75,
    "scale_factor": 0.75,
    "downscale_factor": round(1.0 / 0.75, 6),
    "down_interp": "linear",
    "up_interp": "linear",
    "noise_sigma": 0.0,
    "jpeg_quality": 65,
}

SEVERITY_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "mild": {
        "blur_sigma": (0.5, 1.2),
        "downscale_factor": (1.5, 2.0),
        "noise_sigma": (1.0, 3.0),
        "jpeg_quality": (70, 90),
    },
    "medium": {
        "blur_sigma": (1.0, 2.0),
        "downscale_factor": (2.0, 3.0),
        "noise_sigma": (2.0, 6.0),
        "jpeg_quality": (50, 75),
    },
    "strong": {
        "blur_sigma": (1.5, 3.0),
        "downscale_factor": (3.0, 4.0),
        "noise_sigma": (4.0, 10.0),
        "jpeg_quality": (30, 55),
    },
}

INTERP_MODES: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "area": cv2.INTER_AREA,
    "cubic": cv2.INTER_CUBIC,
}

_REALESRGAN_WARNED = False


def make_sample_seed(video_id: str, crop_idx: int, variant: str) -> int:
    """Deterministic 64-bit seed from (video_id, crop_idx, variant)."""
    digest = hashlib.sha256(f"{video_id}|{crop_idx}|{variant}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def sample_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    """Return up to num_frames uniformly spaced frame indices in [0, total_frames - 1]."""
    if total_frames <= 0 or num_frames <= 0:
        return []
    count = min(total_frames, num_frames)
    indices = np.linspace(0, total_frames - 1, count, dtype=int)
    return list(dict.fromkeys(int(i) for i in indices))


def select_largest_face(bboxes: np.ndarray | list | None) -> tuple[float, float, float, float] | None:
    """Return (x1, y1, x2, y2) of the largest detected bounding box, or None."""
    if bboxes is None or len(bboxes) == 0:
        return None
    arr = np.asarray(bboxes, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    areas = np.maximum(0.0, arr[:, 2] - arr[:, 0]) * np.maximum(0.0, arr[:, 3] - arr[:, 1])
    best_idx = int(np.argmax(areas))
    if areas[best_idx] <= 0:
        return None
    x1, y1, x2, y2 = arr[best_idx, :4]
    return float(x1), float(y1), float(x2), float(y2)


def crop_square_face_rgb(
    frame_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    margin: float = CROP_MARGIN,
    out_size: int = CROP_SIZE,
) -> np.ndarray | None:
    """Square crop around largest face with given margin, resized to out_size x out_size RGB (INTER_AREA)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(bw, bh) * margin

    sx1 = int(round(cx - 0.5 * side))
    sy1 = int(round(cy - 0.5 * side))
    sx2 = sx1 + max(1, int(round(side)))
    sy2 = sy1 + max(1, int(round(side)))

    pad_left = max(0, -sx1)
    pad_top = max(0, -sy1)
    pad_right = max(0, sx2 - w)
    pad_bottom = max(0, sy2 - h)

    cx1 = max(0, sx1)
    cy1 = max(0, sy1)
    cx2 = min(w, sx2)
    cy2 = min(h, sy2)
    if cx2 <= cx1 or cy2 <= cy1:
        return None

    crop_bgr = frame_bgr[cy1:cy2, cx1:cx2]
    if pad_left or pad_top or pad_right or pad_bottom:
        crop_bgr = cv2.copyMakeBorder(
            crop_bgr,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REFLECT_101,
        )

    resized_bgr = cv2.resize(crop_bgr, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)


def extract_crops_from_video(
    video_path: Path,
    detector: Any,
    num_crops: int = 6,
    conf: float = 0.9,
    margin: float = CROP_MARGIN,
    out_size: int = CROP_SIZE,
) -> list[dict]:
    """Extract up to num_crops uniformly spaced square RGB face crops from a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return []

    crops: list[dict] = []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        indices = sample_frame_indices(total_frames, num_crops)
        for crop_idx, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue
            with torch.no_grad():
                bboxes = detector.detect_faces(frame_bgr, conf)
            best_box = select_largest_face(bboxes)
            if best_box is None:
                continue
            crop_rgb = crop_square_face_rgb(frame_bgr, best_box, margin=margin, out_size=out_size)
            if crop_rgb is None:
                continue
            crops.append(
                {
                    "crop_idx": crop_idx,
                    "frame_idx": int(frame_idx),
                    "x_rgb": crop_rgb,
                    "num_faces": int(len(bboxes)) if bboxes is not None else 0,
                }
            )
    finally:
        cap.release()
    return crops


def _jpeg_roundtrip_rgb(img_rgb: np.ndarray, quality: int) -> np.ndarray:
    """Explicit RGB -> BGR JPEG encode -> decode -> BGR -> RGB roundtrip."""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg') failed")
    dec_bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if dec_bgr is None:
        raise RuntimeError("cv2.imdecode('.jpg') failed")
    return cv2.cvtColor(dec_bgr, cv2.COLOR_BGR2RGB)


def degrade_rgb(
    x_rgb: np.ndarray,
    severity: str,
    rng: np.random.Generator,
    mild_mode: str = "variant_e",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply deterministic degradation D(x', severity, rng) in uint8 RGB.

    Order: blur -> downscale -> upscale back to 224 -> Gaussian noise -> JPEG.
    For severity == 'mild' and mild_mode == 'variant_e', reuses the exact v1 Variant e
    parameters per spec.
    """
    if x_rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB input, got {x_rgb.dtype}")
    h, w = x_rgb.shape[:2]

    if severity == "none":
        return x_rgb.copy(), {"severity": "none", "mode": "identity"}

    if severity == "mild" and mild_mode == "variant_e":
        params = {"severity": "mild", "mode": "variant_e", **VARIANT_E_MILD_PARAMS}
        out = cv2.GaussianBlur(x_rgb, tuple(params["blur_ksize"]), float(params["blur_sigma"]))
        small_w = max(1, int(w * float(params["scale_factor"])))
        small_h = max(1, int(h * float(params["scale_factor"])))
        out = cv2.resize(out, (small_w, small_h), interpolation=INTERP_MODES[params["down_interp"]])
        out = cv2.resize(out, (w, h), interpolation=INTERP_MODES[params["up_interp"]])
        out = _jpeg_roundtrip_rgb(out, int(params["jpeg_quality"]))
        return out, params

    if severity not in SEVERITY_RANGES:
        raise ValueError(f"Unknown severity: {severity}")

    spec = SEVERITY_RANGES[severity]
    blur_sigma = float(rng.uniform(*spec["blur_sigma"]))
    downscale_factor = float(rng.uniform(*spec["downscale_factor"]))
    down_interp_name = str(rng.choice(list(INTERP_MODES.keys())))
    noise_sigma = float(rng.uniform(*spec["noise_sigma"]))
    jpeg_quality = int(rng.integers(int(spec["jpeg_quality"][0]), int(spec["jpeg_quality"][1]) + 1))

    # 1. Gaussian blur (continuous sigma -> kernel chosen automatically via ksize=(0,0))
    out = cv2.GaussianBlur(x_rgb, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    # 2. Downscale with randomly chosen interpolation
    small_w = max(1, int(round(w / downscale_factor)))
    small_h = max(1, int(round(h / downscale_factor)))
    out = cv2.resize(out, (small_w, small_h), interpolation=INTERP_MODES[down_interp_name])

    # 3. Upscale back to 224x224 with bicubic
    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)

    # 4. Additive Gaussian noise in 8-bit pixel intensity units, clipped to [0, 255]
    noise = rng.normal(0.0, noise_sigma, size=out.shape).astype(np.float32)
    noisy = np.clip(out.astype(np.float32) + noise, 0.0, 255.0)
    out = np.rint(noisy).astype(np.uint8)

    # 5. JPEG compression (RGB -> BGR -> JPEG -> BGR -> RGB)
    out = _jpeg_roundtrip_rgb(out, jpeg_quality)

    params = {
        "severity": severity,
        "mode": "table",
        "blur_sigma": round(blur_sigma, 4),
        "downscale_factor": round(downscale_factor, 4),
        "down_interp": down_interp_name,
        "up_interp": "cubic",
        "noise_sigma": round(noise_sigma, 4),
        "jpeg_quality": jpeg_quality,
    }
    return out, params


def create_gfpgan_restorer(model_path: Path, device: torch.device) -> Any:
    """Instantiate GFPGANv1.4 restorer with canonical v2 settings."""
    from gfpgan import GFPGANer

    return GFPGANer(
        model_path=str(model_path),
        upscale=1,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
        device=device,
    )


def enhance_rgb(
    img_rgb: np.ndarray,
    restorer: Any,
    weight: float = DEFAULT_E_WEIGHT,
    use_fp16: bool = True,
) -> tuple[np.ndarray | None, bool, str | None]:
    """Run E(img): resize to 512x512 (bicubic), GFPGANv1.4 default full-strength restoration (weight is ignored by v1.4), resize to 224 (INTER_AREA).

    Note: Does NOT seed PyTorch before calling restorer.enhance; GFPGANv1Clean runs with
    randomize_noise=True unless the caller seeds torch beforehand.
    Never substitutes img_rgb on failure; returns (None, False, error_reason).
    """
    h, w = img_rgb.shape[:2]
    try:
        up_rgb = cv2.resize(img_rgb, (GFPGAN_ALIGNED_SIZE, GFPGAN_ALIGNED_SIZE), interpolation=cv2.INTER_CUBIC)
        up_bgr = cv2.cvtColor(up_rgb, cv2.COLOR_RGB2BGR)
        amp_enabled = bool(use_fp16 and torch.cuda.is_available())
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            _, _, restored_bgr = restorer.enhance(
                up_bgr,
                has_aligned=False,
                paste_back=True,
                weight=float(weight),
            )
        if restored_bgr is None or restored_bgr.size == 0:
            return None, False, "no_face_detected"
        out_bgr = cv2.resize(restored_bgr, (w, h), interpolation=cv2.INTER_AREA)
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        return out_rgb, True, None
    except Exception as exc:  # pragma: no cover - defensive runtime catch
        return None, False, f"gfpgan_error:{type(exc).__name__}:{exc}"


def check_realesrgan_available() -> bool:
    """Return True if realesrgan package is importable."""
    try:
        import realesrgan  # noqa: F401
        return True
    except ImportError:
        return False


def upstream_beautify_rgb(
    x_rgb: np.ndarray,
    restorer: Any,
    rng: np.random.Generator,
    use_fp16: bool = True,
) -> tuple[np.ndarray | None, bool, str, str | None]:
    """Apply U(x) upstream beautification.

    Samples a nominal weight ~ U[0.3, 1.0] for metadata logging only; GFPGANv1.4 (GFPGANv1Clean)
    applies default full-strength restoration (weight is ignored by v1.4). Real-ESRGAN is checked
    and explicitly logged as unavailable if missing, using GFPGAN consistently per spec.
    """
    global _REALESRGAN_WARNED
    if not _REALESRGAN_WARNED and not check_realesrgan_available():
        LOGGER.warning("realesrgan package is unavailable in this environment; using GFPGANv1.4 consistently for U(x).")
        _REALESRGAN_WARNED = True

    weight = float(rng.uniform(0.3, 1.0))
    enh_name = f"gfpgan_v1.4_w{weight:.4f}"
    x_prime, ok, err = enhance_rgb(x_rgb, restorer, weight=weight, use_fp16=use_fp16)
    return x_prime, ok, enh_name, err


def compute_psnr_ssim(d_rgb: np.ndarray, e_rgb: np.ndarray) -> tuple[float, float]:
    """Compute PSNR and SSIM between uint8 RGB images d and e."""
    psnr = float(peak_signal_noise_ratio(d_rgb, e_rgb, data_range=255))
    ssim = float(structural_similarity(d_rgb, e_rgb, channel_axis=2, data_range=255))
    return psnr, ssim


def save_png_rgb(path: Path, img_rgb: np.ndarray) -> None:
    """Save uint8 RGB image as lossless PNG with identical encoder settings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_rgb, mode="RGB").save(path, format="PNG", compress_level=3)


def load_png_rgb(path: Path) -> np.ndarray:
    """Load lossless RGB image as uint8 numpy array."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def build_pair(
    x_rgb: np.ndarray,
    video_id: str,
    crop_idx: int,
    variant: str,
    severity: str,
    u: int,
    restorer: Any,
    mild_mode: str = "variant_e",
    use_fp16: bool = True,
    compute_enh2: bool = False,
) -> dict[str, Any]:
    """Run canonical v2 pair pipeline: x -> x'=U(x) -> d=D(x', severity) -> e=E(d) (+ optional e2=E(e))."""
    seed = make_sample_seed(video_id, crop_idx, variant)
    rng = np.random.default_rng(seed)

    if int(u) == 1:
        x_prime, u_ok, upstream_enhancer, u_err = upstream_beautify_rgb(x_rgb, restorer, rng, use_fp16=use_fp16)
        if not u_ok or x_prime is None:
            return {
                "seed": seed,
                "u": int(u),
                "upstream_enhancer": upstream_enhancer,
                "enh_ok": False,
                "error": f"upstream_failed:{u_err}",
                "x_prime_rgb": None,
                "d_rgb": None,
                "e_rgb": None,
                "e2_rgb": None,
                "enh2_ok": False,
                "degrade_params_json": json.dumps({"severity": severity, "skipped": "upstream_failed"}),
                "psnr_d_e": None,
                "ssim_d_e": None,
            }
    else:
        x_prime = x_rgb
        upstream_enhancer = "none"

    d_rgb, deg_params = degrade_rgb(x_prime, severity=severity, rng=rng, mild_mode=mild_mode)
    e_rgb, enh_ok, e_err = enhance_rgb(d_rgb, restorer, weight=DEFAULT_E_WEIGHT, use_fp16=use_fp16)
    if not enh_ok or e_rgb is None:
        return {
            "seed": seed,
            "u": int(u),
            "upstream_enhancer": upstream_enhancer,
            "enh_ok": False,
            "error": e_err or "enhance_failed",
            "x_prime_rgb": x_prime,
            "d_rgb": d_rgb,
            "e_rgb": None,
            "e2_rgb": None,
            "enh2_ok": False,
            "degrade_params_json": json.dumps(deg_params),
            "psnr_d_e": None,
            "ssim_d_e": None,
        }

    psnr, ssim = compute_psnr_ssim(d_rgb, e_rgb)
    e2_rgb = None
    enh2_ok = False
    if compute_enh2:
        e2_rgb, enh2_ok, _ = enhance_rgb(e_rgb, restorer, weight=DEFAULT_E_WEIGHT, use_fp16=use_fp16)

    return {
        "seed": seed,
        "u": int(u),
        "upstream_enhancer": upstream_enhancer,
        "enh_ok": True,
        "error": None,
        "x_prime_rgb": x_prime,
        "d_rgb": d_rgb,
        "e_rgb": e_rgb,
        "e2_rgb": e2_rgb,
        "enh2_ok": enh2_ok,
        "degrade_params_json": json.dumps(deg_params),
        "psnr_d_e": round(psnr, 4),
        "ssim_d_e": round(ssim, 6),
    }
