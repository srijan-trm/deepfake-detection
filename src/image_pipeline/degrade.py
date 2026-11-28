"""Image degradation pipeline: blur → downscale → upscale → JPEG compression."""

import cv2
import numpy as np


def degrade(
    img: np.ndarray,
    blur_ksize: tuple = (7, 7),
    blur_sigma: float = 1.5,
    scale_factor: float = 0.5,
    jpeg_quality: int = 30,
) -> np.ndarray:
    """Apply degradation to a BGR numpy image (as loaded by cv2).

    Pipeline:
        1. Gaussian blur
        2. Downscale by *scale_factor*
        3. Upscale back to original resolution
        4. JPEG re-compression in memory
    """
    # 1. Gaussian blur
    img = cv2.GaussianBlur(img, blur_ksize, blur_sigma)

    # 2. Downscale
    h, w = img.shape[:2]
    small = cv2.resize(
        img,
        (int(w * scale_factor), int(h * scale_factor)),
        interpolation=cv2.INTER_LINEAR,
    )

    # 3. Upscale back to original size
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 4. JPEG re-compression
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    _, enc = cv2.imencode(".jpg", img, encode_param)
    img = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    return img
