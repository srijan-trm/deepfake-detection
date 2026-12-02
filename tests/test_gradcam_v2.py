"""Unit tests for v2 Grad-CAM generation (Model A and dual-stream Model C)."""

from __future__ import annotations

import numpy as np
import torch

from scripts.gradcam_v2 import compute_v2_gradcam
from src.models import build_v2_model


def test_gradcam_v2_shapes_and_range() -> None:
    d = torch.randn(1, 3, 224, 224)
    e = torch.randn(1, 3, 224, 224)
    r = torch.randn(1, 3, 224, 224)

    ma = build_v2_model("A", pretrained=False).eval()
    maps_a, pa = compute_v2_gradcam(ma, d, e, None)
    assert "d" in maps_a
    assert maps_a["d"].shape == (224, 224)
    assert 0.0 <= float(maps_a["d"].min()) <= float(maps_a["d"].max()) <= 1.0
    assert 0.0 <= pa <= 1.0

    mc = build_v2_model("C", fusion="resid", pretrained=False, share_encoder=False).eval()
    maps_c, pc = compute_v2_gradcam(mc, d, e, r)
    for k in ("d", "e", "fused"):
        assert k in maps_c
        assert maps_c[k].shape == (224, 224)
        assert np.isfinite(maps_c[k]).all()
        assert 0.0 <= float(maps_c[k].min()) <= float(maps_c[k].max()) <= 1.0
    assert 0.0 <= pc <= 1.0
