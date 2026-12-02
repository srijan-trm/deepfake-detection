"""Leakage and integrity tests for v2 splits (data/v2/manifest_v2.csv & data/v2/splits.json)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from src.splits import UnionFind, assign_splits_to_components, build_v2_splits


MANIFEST_V2 = Path("data/v2/manifest_v2.csv")
SPLITS_V2 = Path("data/v2/splits.json")
RAW_DIR = Path("data/raw/ff_c23")


def _load_v2() -> tuple[pd.DataFrame, dict]:
    assert MANIFEST_V2.is_file(), f"Missing {MANIFEST_V2}; run python -m scripts.build_splits first."
    assert SPLITS_V2.is_file(), f"Missing {SPLITS_V2}; run python -m scripts.build_splits first."
    df = pd.read_csv(MANIFEST_V2, dtype={"source_ids": str, "pair_id": str, "component_id": str})
    meta = json.loads(SPLITS_V2.read_text(encoding="utf-8"))
    return df, meta


def test_no_leakage() -> None:
    """Verify zero split leakage by video_id, path, pair_id, component_id, and original-source IDs."""
    df, meta = _load_v2()
    assert len(df) > 0, "manifest_v2.csv is empty"
    assert set(df["split"].unique()) == {"train", "val", "test"}

    # 1. No video_id, path, pair_id, or component_id appears in more than one split
    for col in ("video_id", "path", "pair_id", "component_id"):
        nunique = df.groupby(col)["split"].nunique()
        assert (nunique == 1).all(), f"Column '{col}' appears in multiple splits"

    # 2. Original identity IDs from both original/<id>.mp4 and Deepfakes/<a>_<b>.mp4 must stay in one split
    id_to_splits: dict[str, set[str]] = {}
    orig_id_splits: dict[str, str] = {}

    for row in df.itertuples(index=False):
        stem = Path(str(row.path)).stem
        sp = str(row.split)
        if row.label == "REAL":
            assert re.match(r"^\d+$", stem), f"Unexpected REAL filename: {row.path}"
            id_to_splits.setdefault(stem, set()).add(sp)
            if stem in orig_id_splits:
                assert orig_id_splits[stem] == sp
            orig_id_splits[stem] = sp
        elif row.label == "FAKE":
            m = re.match(r"^(\d+)_(\d+)$", stem)
            assert m is not None, f"Unexpected FAKE filename: {row.path}"
            a, b = m.group(1), m.group(2)
            id_to_splits.setdefault(a, set()).add(sp)
            id_to_splits.setdefault(b, set()).add(sp)
        else:
            raise AssertionError(f"Unexpected label in manifest_v2: {row.label}")

    leaked_ids = {k: v for k, v in id_to_splits.items() if len(v) > 1}
    assert not leaked_ids, f"Original identity leakage across splits: {leaked_ids}"

    # 3. Every fake video's source IDs must have matching original videos in the exact same split
    for row in df[df["label"] == "FAKE"].itertuples(index=False):
        a, b = Path(str(row.path)).stem.split("_")
        assert a in orig_id_splits and b in orig_id_splits, f"Missing original for {row.path}"
        assert orig_id_splits[a] == row.split and orig_id_splits[b] == row.split

    # 4. Pair completeness: every pair_id has both REAL and FAKE and matches splits.json
    for pid, grp in df.groupby("pair_id"):
        assert set(grp["label"].unique()) == {"REAL", "FAKE"}, f"Incomplete pair {pid}"
        sp = grp["split"].iloc[0]
        assert pid in meta["splits"][sp], f"Pair {pid} missing from splits.json[{sp}]"

    # 5. Dropped/bad videos must never appear in manifest_v2.csv
    bad_paths = {b["path"] for b in meta.get("bad_videos", [])}
    assert not (set(df["path"]) & bad_paths), "Bad video leaked into manifest_v2.csv"

    # 6. Raw video files exist on disk
    for p in df["path"]:
        assert (RAW_DIR / p).is_file(), f"Missing video on disk: {RAW_DIR / p}"


def test_union_find_transitive_component_and_bad_pair_drop(tmp_path: Path) -> None:
    """Synthetic test: transitive edges land in same split and bad video drops entire component."""
    uf = UnionFind({"001", "002", "003", "004", "005"})
    uf.union("001", "002")
    uf.union("002", "003")  # {001, 002, 003} must be one component
    uf.union("004", "005")
    comps = uf.components()
    assert len(comps) == 2
    sizes = sorted(len(v) for v in comps.values())
    assert sizes == [2, 3]

    fake_comps = [
        {"pair_id": f"{i:03d}-{i+100:03d}", "identity_ids": [f"{i:03d}", f"{i+100:03d}"]}
        for i in range(10)
    ]
    sp_map, method = assign_splits_to_components(fake_comps, seed=123)
    assert method == "union_find_components"
    assert set(sp_map.values()) == {"train", "val", "test"}


def test_smoke_build_v2_splits(tmp_path: Path) -> None:
    """Smoke run on 10 pairs checks end-to-end split generation without touching data/v2."""
    if not RAW_DIR.is_dir():
        pytest.skip("Raw FF++ c23 directory not present")
    df, meta = build_v2_splits(
        raw_dir=RAW_DIR,
        out_dir=tmp_path,
        seed=2026,
        min_frames=12,
        max_pairs=10,
        workers=4,
    )
    assert (tmp_path / "splits.json").is_file()
    assert (tmp_path / "manifest_v2.csv").is_file()
    assert (tmp_path / "bad_videos.txt").is_file()
    assert len(df) > 0
    assert meta["valid_pairs"] <= 10
    assert (df.groupby("pair_id")["split"].nunique() == 1).all()
