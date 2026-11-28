"""Tests validating data/faces/index.csv against manifest.csv and image invariants."""

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image


MANIFEST_PATH = Path("manifest.csv")
INDEX_PATH = Path("data/faces/index.csv")
SKIPPED_PATH = Path("data/faces/skipped.txt")
EXPECTED_COLUMNS = ["crop_path", "video", "label", "split", "pair_id", "frame_idx"]
EXPECTED_SIZE = (224, 224)
MAX_FRAMES_PER_VIDEO = 8


@pytest.fixture(scope="module")
def index_df() -> pd.DataFrame:
    assert INDEX_PATH.exists(), f"Missing {INDEX_PATH}; run src.data.extract_faces first."
    df = pd.read_csv(INDEX_PATH)
    assert len(df) > 0, f"{INDEX_PATH} is empty."
    return df


@pytest.fixture(scope="module")
def manifest_df() -> pd.DataFrame:
    assert MANIFEST_PATH.exists(), f"Missing {MANIFEST_PATH}."
    return pd.read_csv(MANIFEST_PATH)


def test_schema_and_no_nulls(index_df: pd.DataFrame) -> None:
    assert list(index_df.columns) == EXPECTED_COLUMNS
    assert not index_df.isna().any().any(), "index.csv contains null/NaN values"


def test_no_duplicate_entries(index_df: pd.DataFrame) -> None:
    assert index_df["crop_path"].is_unique, "Duplicate crop_path entries found"
    dups = index_df.duplicated(subset=["video", "frame_idx"])
    assert not dups.any(), "Duplicate (video, frame_idx) entries found"


def test_crop_files_exist_and_are_224x224(index_df: pd.DataFrame) -> None:
    for row in index_df.itertuples(index=False):
        crop_path = Path(row.crop_path)
        assert crop_path.exists(), f"Missing crop file: {crop_path}"
        assert crop_path.suffix.lower() == ".jpg"
        assert crop_path.stat().st_size > 0, f"Empty crop file: {crop_path}"

        expected_parent = Path("data/faces") / str(row.split) / str(row.label)
        assert crop_path.parent == expected_parent, (
            f"Unexpected folder for {crop_path}: expected {expected_parent}"
        )
        video_stem = Path(str(row.video)).stem
        assert crop_path.name.startswith(f"{video_stem}_f"), (
            f"Unexpected filename {crop_path.name} for video {row.video}"
        )

        with Image.open(crop_path) as img:
            assert img.size == EXPECTED_SIZE, f"{crop_path} has size {img.size}, expected {EXPECTED_SIZE}"
            assert img.mode == "RGB", f"{crop_path} has mode {img.mode}, expected RGB"


def test_matches_manifest_without_altering_splits(
    index_df: pd.DataFrame, manifest_df: pd.DataFrame
) -> None:
    manifest_lookup = manifest_df.set_index("path")[["label", "split", "pair_id"]].to_dict("index")
    for row in index_df.itertuples(index=False):
        assert row.video in manifest_lookup, f"Video {row.video} not found in manifest.csv"
        ref = manifest_lookup[row.video]
        assert row.label == ref["label"], f"Label mismatch for {row.video}"
        assert row.split == ref["split"], f"Split mismatch for {row.video}"
        assert row.pair_id == ref["pair_id"], f"Pair ID mismatch for {row.video}"


def test_no_video_or_pair_split_leakage(index_df: pd.DataFrame) -> None:
    video_splits = index_df.groupby("video")["split"].nunique()
    assert (video_splits == 1).all(), "A video appears in multiple splits"

    pair_splits = index_df.groupby("pair_id")["split"].nunique()
    assert (pair_splits == 1).all(), "A pair_id appears in multiple splits"


def test_fake_source_ids_match_original_splits(index_df: pd.DataFrame) -> None:
    """Verify each fake's source IDs (e.g. 263 and 284 in 263_284) are in the same split as their originals."""
    real_videos = index_df[index_df["label"] == "REAL"][["video", "split"]].drop_duplicates()
    real_id_splits: dict[str, set[str]] = {}
    for row in real_videos.itertuples(index=False):
        orig_id = Path(str(row.video)).stem
        real_id_splits.setdefault(orig_id, set()).add(str(row.split))

    for orig_id, splits in real_id_splits.items():
        assert len(splits) == 1, f"Original ID {orig_id} appears in multiple splits: {splits}"

    fake_videos = index_df[index_df["label"] == "FAKE"][["video", "split"]].drop_duplicates()
    for row in fake_videos.itertuples(index=False):
        stem = Path(str(row.video)).stem
        src_ids = stem.split("_")
        assert len(src_ids) == 2, f"Unexpected fake video name format: {row.video}"
        for src_id in src_ids:
            assert src_id in real_id_splits, f"Missing original for source ID {src_id} (from {row.video})"
            assert real_id_splits[src_id] == {str(row.split)}, (
                f"Split leakage: fake {row.video} is in {row.split}, "
                f"but original {src_id} is in {real_id_splits[src_id]}"
            )


def test_frame_counts_and_indices_valid(index_df: pd.DataFrame) -> None:
    assert (index_df["frame_idx"] >= 0).all(), "Negative frame_idx found"
    counts = index_df.groupby("video").size()
    assert (counts >= 1).all() and (counts <= MAX_FRAMES_PER_VIDEO).all(), (
        f"Unexpected per-video frame counts: min={counts.min()}, max={counts.max()}"
    )
    for video, group in index_df.groupby("video", sort=False):
        indices = group["frame_idx"].tolist()
        assert indices == sorted(indices), f"Frame indices not sorted for {video}: {indices}"


def test_no_overlap_with_skipped(index_df: pd.DataFrame) -> None:
    if not SKIPPED_PATH.exists():
        return
    skipped = {
        line.strip().split("\t", 1)[0].strip()
        for line in SKIPPED_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    indexed_videos = set(index_df["video"].astype(str))
    overlap = indexed_videos & skipped
    assert not overlap, f"Videos present in both index.csv and skipped.txt: {sorted(overlap)}"
