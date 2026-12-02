"""Unit and cache-integrity tests for src/pairs.py and scripts/build_cache.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.build_cache import compute_failure_report
from src.pairs import (
    CROP_SIZE,
    build_pair,
    compute_psnr_ssim,
    degrade_rgb,
    enhance_rgb,
    make_sample_seed,
)


class _DummyRestorer:
    """Deterministic fake GFPGAN restorer for fast unit tests."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def enhance(self, img_bgr, has_aligned: bool = False, paste_back: bool = True, weight: float = 0.3):
        if self.fail:
            return None, None, None
        # Deterministic slight sharpening/shift-free modification so e != d while preserving geometry
        out = np.clip(img_bgr.astype(np.int16) + 3, 0, 255).astype(np.uint8)
        return None, None, out


def _synthetic_face(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(40, 210, size=(CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
    # Add geometric structure so SSIM/alignment is meaningful
    img[60:160, 70:150, :] = np.clip(img[60:160, 70:150, :].astype(np.int16) + 25, 0, 255).astype(np.uint8)
    return img


def test_degrade_and_enhance_deterministic_same_seed() -> None:
    x = _synthetic_face()
    restorer = _DummyRestorer(fail=False)

    res1 = build_pair(x, "original_001", 0, "tr0", "medium", u=1, restorer=restorer, use_fp16=False)
    res2 = build_pair(x, "original_001", 0, "tr0", "medium", u=1, restorer=restorer, use_fp16=False)

    assert res1["enh_ok"] is True and res2["enh_ok"] is True
    assert res1["seed"] == res2["seed"]
    assert res1["degrade_params_json"] == res2["degrade_params_json"]
    assert np.array_equal(res1["d_rgb"], res2["d_rgb"])
    assert np.array_equal(res1["e_rgb"], res2["e_rgb"])


def test_different_seeds_give_different_degraded_outputs() -> None:
    x = _synthetic_face()
    for sev in ("medium", "strong"):
        rng1 = np.random.default_rng(make_sample_seed("original_001", 0, "v0"))
        rng2 = np.random.default_rng(make_sample_seed("original_001", 1, "v0"))
        d1, p1 = degrade_rgb(x, severity=sev, rng=rng1)
        d2, p2 = degrade_rgb(x, severity=sev, rng=rng2)
        assert not np.array_equal(d1, d2), f"Expected different degraded outputs for {sev}"
        assert p1 != p2

    # Also verify mild in table mode varies across seeds
    rng_a = np.random.default_rng(make_sample_seed("original_001", 0, "va"))
    rng_b = np.random.default_rng(make_sample_seed("original_001", 1, "vb"))
    dm1, _ = degrade_rgb(x, severity="mild", rng=rng_a, mild_mode="table")
    dm2, _ = degrade_rgb(x, severity="mild", rng=rng_b, mild_mode="table")
    assert not np.array_equal(dm1, dm2)


def test_d_and_e_geometry_and_not_byte_identical() -> None:
    x = _synthetic_face()
    restorer = _DummyRestorer(fail=False)
    res = build_pair(x, "Deepfakes_001_002", 2, "mild_u0", "mild", u=0, restorer=restorer, use_fp16=False)

    d, e = res["d_rgb"], res["e_rgb"]
    assert d is not None and e is not None
    assert d.shape == (CROP_SIZE, CROP_SIZE, 3)
    assert e.shape == (CROP_SIZE, CROP_SIZE, 3)
    assert d.dtype == np.uint8 and e.dtype == np.uint8
    assert not np.array_equal(d, e), "e must not be byte-identical to d"

    psnr, ssim = compute_psnr_ssim(d, e)
    assert np.isfinite(psnr) and np.isfinite(ssim)
    assert res["psnr_d_e"] is not None and res["ssim_d_e"] is not None


def test_gfpgan_failure_drops_sample_and_never_substitutes_d() -> None:
    x = _synthetic_face()
    failing = _DummyRestorer(fail=True)

    out_e, ok, err = enhance_rgb(x, failing, weight=0.3, use_fp16=False)
    assert ok is False
    assert out_e is None
    assert err == "no_face_detected"

    res = build_pair(x, "original_005", 1, "mild_u0", "mild", u=0, restorer=failing, use_fp16=False)
    assert res["enh_ok"] is False
    assert res["e_rgb"] is None

    # Upstream enhancer failure also sets enh_ok=False
    res_u = build_pair(x, "original_005", 1, "mild_u1", "mild", u=1, restorer=failing, use_fp16=False)
    assert res_u["enh_ok"] is False
    assert res_u["e_rgb"] is None


def test_failure_report_checks_2pp_rule_and_no_failed_in_manifest() -> None:
    attempts = pd.DataFrame(
        [
            {"video_id": "v1", "pair_id": "p1", "split": "val", "label": "REAL", "crop_idx": 0, "severity": "mild", "u": 0, "enh_ok": True},
            {"video_id": "v2", "pair_id": "p1", "split": "val", "label": "FAKE", "crop_idx": 0, "severity": "mild", "u": 0, "enh_ok": False},
        ]
    )
    rep = compute_failure_report(attempts)
    assert rep["total_dropped"] == 1
    assert rep["stop_triggered"] is True

    cache_manifest = Path("data/v2/cache/cache_manifest.csv")
    if cache_manifest.is_file():
        df = pd.read_csv(cache_manifest)
        assert df["enh_ok"].astype(str).str.lower().isin(["true", "1"]).all(), (
            "Failed enhancement sample appeared in final cache_manifest.csv"
        )
        assert not df["psnr_d_e"].isna().any()
        assert not df["ssim_d_e"].isna().any()
