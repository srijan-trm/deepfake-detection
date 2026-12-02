"""Union-find pair grouping, OpenCV video validation, and leakage-free split utilities for v2."""

from __future__ import annotations

import json
import logging
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)
FAKE_NAME_RE = re.compile(r"^(\d+)_(\d+)$")
ORIG_NAME_RE = re.compile(r"^(\d+)$")


@dataclass(frozen=True)
class VideoCheckResult:
    rel_path: str
    ok: bool
    reason: str
    frame_count: int
    fps: float
    width: int
    height: int
    size_mb: float


def validate_video_file(
    raw_dir: Path,
    rel_path: str,
    min_frames: int = 12,
    probe_samples: int = 3,
) -> VideoCheckResult:
    """Open a video with OpenCV, verify frame count >= min_frames and decodable sampled frames."""
    full_path = raw_dir / rel_path
    if not full_path.is_file():
        return VideoCheckResult(rel_path, False, "missing_file", 0, 0.0, 0, 0, 0.0)

    size_mb = round(full_path.stat().st_size / 1e6, 4)
    cap = cv2.VideoCapture(str(full_path))
    if not cap.isOpened():
        cap.release()
        return VideoCheckResult(rel_path, False, "cannot_open", 0, 0.0, 0, 0, size_mb)

    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if frame_count < min_frames:
            return VideoCheckResult(
                rel_path, False, f"insufficient_frames:{frame_count}<{min_frames}",
                frame_count, fps, width, height, size_mb,
            )
        if width <= 0 or height <= 0:
            return VideoCheckResult(
                rel_path, False, f"invalid_dimensions:{width}x{height}",
                frame_count, fps, width, height, size_mb,
            )

        n_check = min(probe_samples, frame_count)
        indices = np.linspace(0, max(0, frame_count - 3), n_check, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                return VideoCheckResult(
                    rel_path, False, f"decode_failed_at_frame:{int(idx)}",
                    frame_count, fps, width, height, size_mb,
                )

        return VideoCheckResult(rel_path, True, "ok", frame_count, fps, width, height, size_mb)
    finally:
        cap.release()


class UnionFind:
    """Disjoint-set structure over string identity IDs."""

    def __init__(self, items: list[str] | set[str]) -> None:
        self.parent: dict[str, str] = {x: x for x in items}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.add(a)
        self.add(b)
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb

    def components(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for x in sorted(self.parent):
            root = self.find(x)
            groups.setdefault(root, []).append(x)
        return groups


def discover_ffpp_components(raw_dir: Path) -> list[dict]:
    """Discover all FF++ c23 original + Deepfakes videos and group them by identity connected components."""
    orig_dir = raw_dir / "original"
    fake_dir = raw_dir / "Deepfakes"
    if not orig_dir.is_dir() or not fake_dir.is_dir():
        raise FileNotFoundError(f"Expected original/ and Deepfakes/ inside {raw_dir}")

    orig_by_id: dict[str, str] = {}
    for p in sorted(orig_dir.glob("*.mp4")):
        m = ORIG_NAME_RE.match(p.stem)
        if m:
            orig_by_id[m.group(1)] = f"original/{p.name}"

    fakes_list: list[tuple[str, str, str]] = []
    for p in sorted(fake_dir.glob("*.mp4")):
        m = FAKE_NAME_RE.match(p.stem)
        if m:
            fakes_list.append((m.group(1), m.group(2), f"Deepfakes/{p.name}"))

    all_ids = set(orig_by_id.keys())
    for a, b, _ in fakes_list:
        all_ids.add(a)
        all_ids.add(b)

    uf = UnionFind(all_ids)
    for a, b, _ in fakes_list:
        uf.union(a, b)

    comp_map = uf.components()
    comp_videos: dict[str, list[dict]] = {root: [] for root in comp_map}

    for oid, rel in sorted(orig_by_id.items()):
        root = uf.find(oid)
        comp_videos[root].append(
            {
                "path": rel,
                "video_id": f"original_{oid}",
                "label": "REAL",
                "binary_label": 0,
                "source_ids": oid,
            }
        )

    for a, b, rel in fakes_list:
        root = uf.find(a)
        comp_videos[root].append(
            {
                "path": rel,
                "video_id": f"Deepfakes_{a}_{b}",
                "label": "FAKE",
                "binary_label": 1,
                "source_ids": f"{a},{b}",
            }
        )

    components: list[dict] = []
    for root, id_list in sorted(comp_map.items(), key=lambda kv: "-".join(kv[1])):
        pair_id = "-".join(sorted(id_list))
        components.append(
            {
                "component_id": pair_id,
                "pair_id": pair_id,
                "identity_ids": sorted(id_list),
                "videos": sorted(comp_videos[root], key=lambda v: v["path"]),
            }
        )
    return components


def find_official_ffpp_splits(raw_dir: Path) -> dict[str, list[tuple[str, str]]] | None:
    """Look for official FF++ train/val/test JSON split files on disk if present."""
    candidates = [
        raw_dir / "splits",
        raw_dir.parent / "splits",
        Path("configs/ffpp_splits"),
    ]
    names = ("train.json", "val.json", "test.json")
    for base in candidates:
        if base.is_dir() and all((base / n).is_file() for n in names):
            out: dict[str, list[tuple[str, str]]] = {}
            for sp, fname in zip(("train", "val", "test"), names):
                pairs = json.loads((base / fname).read_text(encoding="utf-8"))
                out[sp] = [(str(a), str(b)) for a, b in pairs]
            return out
    return None


def assign_splits_to_components(
    components: list[dict],
    seed: int = 2026,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    official_splits: dict[str, list[tuple[str, str]]] | None = None,
) -> tuple[dict[str, str], str]:
    """Assign each valid component to train/val/test. Returns (pair_id -> split, method_name)."""
    if official_splits is not None:
        id_to_split: dict[str, str] = {}
        for sp, pairs in official_splits.items():
            for a, b in pairs:
                id_to_split[a] = sp
                id_to_split[b] = sp
        comp_split: dict[str, str] = {}
        for comp in components:
            found = {id_to_split[i] for i in comp["identity_ids"] if i in id_to_split}
            if len(found) == 1:
                comp_split[comp["pair_id"]] = next(iter(found))
            else:
                raise ValueError(f"Component {comp['pair_id']} conflicts with official splits: {found}")
        return comp_split, "official_ffpp_json"

    ordered = [c["pair_id"] for c in sorted(components, key=lambda c: c["pair_id"])]
    rng = random.Random(seed)
    rng.shuffle(ordered)

    n = len(ordered)
    n_train = int(round(train_ratio * n))
    n_val = int(round(val_ratio * n))
    if n >= 3:
        n_train = max(1, min(n - 2, n_train))
        n_val = max(1, min(n - n_train - 1, n_val))

    comp_split = {}
    for idx, pid in enumerate(ordered):
        if idx < n_train:
            comp_split[pid] = "train"
        elif idx < n_train + n_val:
            comp_split[pid] = "val"
        else:
            comp_split[pid] = "test"
    return comp_split, "union_find_components"


def build_v2_splits(
    raw_dir: Path,
    out_dir: Path,
    seed: int = 2026,
    min_frames: int = 12,
    max_pairs: int = 0,
    allowed_pair_ids: set[str] | None = None,
    workers: int = 4,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, dict]:
    """Validate all raw videos, drop bad pairs, split components, and write splits.json + manifest_v2.csv."""
    components = discover_ffpp_components(raw_dir)
    if allowed_pair_ids is not None:
        components = [c for c in components if c["pair_id"] in allowed_pair_ids]
    if max_pairs > 0:
        components = components[:max_pairs]

    all_rel_paths = [v["path"] for c in components for v in c["videos"]]
    results_map: dict[str, VideoCheckResult] = {}
    total_vids = len(all_rel_paths)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, res in enumerate(
            ex.map(lambda rp: validate_video_file(raw_dir, rp, min_frames=min_frames), all_rel_paths),
            start=1,
        ):
            results_map[res.rel_path] = res
            if i % 200 == 0 or i == total_vids:
                LOGGER.info("Validated %d / %d videos", i, total_vids)

    bad_records: list[dict] = []
    dropped_pairs: list[dict] = []
    valid_components: list[dict] = []

    for comp in components:
        comp_bad = []
        # Require at least one REAL and one FAKE and all expected members present & valid
        has_real = any(v["label"] == "REAL" for v in comp["videos"])
        has_fake = any(v["label"] == "FAKE" for v in comp["videos"])
        if not (has_real and has_fake):
            comp_bad.append({"path": comp["pair_id"], "reason": "incomplete_pair_members"})

        for v in comp["videos"]:
            chk = results_map[v["path"]]
            if not chk.ok:
                bad_records.append({"path": chk.rel_path, "pair_id": comp["pair_id"], "reason": chk.reason})
                comp_bad.append({"path": chk.rel_path, "reason": chk.reason})

        if comp_bad:
            dropped_pairs.append({"pair_id": comp["pair_id"], "reasons": comp_bad})
        else:
            valid_components.append(comp)

    official = find_official_ffpp_splits(raw_dir)
    comp_split, split_method = assign_splits_to_components(
        valid_components,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        official_splits=official,
    )

    rows: list[dict] = []
    splits_by_name: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    video_to_split: dict[str, str] = {}
    identity_to_split: dict[str, str] = {}

    for comp in valid_components:
        pid = comp["pair_id"]
        sp = comp_split[pid]
        splits_by_name[sp].append(pid)
        for oid in comp["identity_ids"]:
            identity_to_split[oid] = sp
        for v in comp["videos"]:
            chk = results_map[v["path"]]
            video_to_split[v["video_id"]] = sp
            rows.append(
                {
                    "path": v["path"],
                    "video_id": v["video_id"],
                    "label": v["label"],
                    "binary_label": v["binary_label"],
                    "split": sp,
                    "pair_id": pid,
                    "component_id": comp["component_id"],
                    "source_ids": v["source_ids"],
                    "frame_count": chk.frame_count,
                    "fps": round(chk.fps, 3),
                    "width": chk.width,
                    "height": chk.height,
                    "size_mb": chk.size_mb,
                }
            )

    manifest_df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)

    bad_path = out_dir / "bad_videos.txt"
    if bad_records:
        bad_lines = [f"{r['path']}\t{r['pair_id']}\t{r['reason']}" for r in bad_records]
        bad_path.write_text("\n".join(bad_lines) + "\n", encoding="utf-8")
    else:
        bad_path.write_text("# No corrupt or insufficient-frame videos found.\n", encoding="utf-8")

    counts_videos = manifest_df.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict()
    counts_pairs = {sp: len(pids) for sp, pids in splits_by_name.items()}

    splits_meta = {
        "seed": seed,
        "split_method": split_method,
        "grouping_logic": (
            "Union-find connected components over original integer IDs with undirected edges "
            "from every Deepfakes/<a>_<b>.mp4 video. If any video in a component fails OpenCV "
            "readability or min_frames check, the entire component/pair is dropped."
        ),
        "raw_dir": raw_dir.as_posix(),
        "min_frames": min_frames,
        "total_discovered_pairs": len(components),
        "valid_pairs": len(valid_components),
        "dropped_pairs_count": len(dropped_pairs),
        "dropped_pairs": dropped_pairs,
        "bad_videos_count": len(bad_records),
        "bad_videos": bad_records,
        "counts_pairs_per_split": counts_pairs,
        "counts_videos_per_split_class": counts_videos,
        "splits": {sp: sorted(pids) for sp, pids in splits_by_name.items()},
        "identity_to_split": identity_to_split,
        "video_to_split": video_to_split,
    }

    (out_dir / "splits.json").write_text(json.dumps(splits_meta, indent=2), encoding="utf-8")
    manifest_df.to_csv(out_dir / "manifest_v2.csv", index=False)
    return manifest_df, splits_meta
