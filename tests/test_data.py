"""Tests for src/data.py: paired transforms, marker-image alignment, and group-balanced sampler."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import GroupBalancedSampler, PairDataset, PairedTransform


def _asymmetric_marker_image(size: int = 224) -> np.ndarray:
    """Create an asymmetric RGB marker image to detect any spatial/colour transform mismatch."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    # Distinct coloured corner blocks and asymmetric bars
    img[10:60, 10:80, 0] = 220
    img[140:200, 130:210, 1] = 200
    img[30:180, 170:190, 2] = 230
    for i in range(size):
        img[i, (i * 2) % size, :] = [180, 120, 60]
    return img


def test_paired_transforms_identical_across_streams() -> None:
    marker = _asymmetric_marker_image()
    tf = PairedTransform(is_train=True, seed=99)

    for _ in range(10):
        d_t, e_t, r_t = tf(marker, marker.copy(), include_residual=True)
        assert d_t.shape == (3, 224, 224)
        assert e_t.shape == (3, 224, 224)
        assert r_t is not None and r_t.shape == (3, 224, 224)
        assert torch.equal(d_t, e_t), "d and e received different random transforms!"
        assert torch.all(r_t == 0.0), "Residual r must be 0 when d == e"

    # Non-identical pair: e = marker + small spatial shift-free offset in one quadrant
    marker_e = marker.copy()
    marker_e[40:90, 40:90, 0] = np.clip(marker_e[40:90, 40:90, 0].astype(np.int16) + 20, 0, 255).astype(np.uint8)
    d2, e2, r2 = tf(marker, marker_e, include_residual=True)
    assert not torch.equal(d2, e2)
    assert r2 is not None and float(r2.abs().max()) > 0.0


def test_group_balanced_sampler_equal_groups() -> None:
    # Imbalanced 70/30 u=0 vs u=1 across REAL/FAKE
    groups = ([0] * 700) + ([1] * 300) + ([2] * 700) + ([3] * 300)
    sampler = GroupBalancedSampler(groups, seed=42)
    drawn = list(sampler)
    counts = Counter(groups[i] for i in drawn)
    assert set(counts.keys()) == {0, 1, 2, 3}
    vals = list(counts.values())
    assert max(vals) - min(vals) == 0, f"Groups not balanced: {counts}"
    assert vals[0] == len(drawn) // 4


def test_pair_dataset_and_sampler_on_v2_cache() -> None:
    cache_csv = Path("data/v2/cache/cache_manifest.csv")
    if not cache_csv.is_file():
        pytest.skip("data/v2/cache/cache_manifest.csv not present")

    df = pd.read_csv(cache_csv)
    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    ds = PairDataset(tr_df, transform=PairedTransform(is_train=True, seed=7), include_residual=True)
    sampler = GroupBalancedSampler(ds.group_vals, seed=7)

    counts = Counter(ds.group_vals[i] for i in sampler)
    assert len(counts) == 4
    assert max(counts.values()) == min(counts.values())

    sample = ds[0]
    assert set(["d", "e", "r", "y", "class3", "group", "u", "severity", "video_id", "pair_id"]).issubset(sample.keys())
    assert sample["d"].shape == (3, 224, 224)
    assert sample["e"].shape == (3, 224, 224)
    assert sample["r"].shape == (3, 224, 224)
    assert sample["y"].item() in (0.0, 1.0)
    assert sample["class3"].item() in (0, 1, 2)
    assert sample["group"].item() in (0, 1, 2, 3)
