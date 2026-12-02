"""v2 Dataset, paired geometric/colour augmentations, and 4-group balanced sampler.

Imports image loading from src/pairs.py (single source of truth).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from src.pairs import CROP_SIZE, load_png_rgb


PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CLASSES_3 = ("REAL", "ENHANCED-REAL", "FAKE")
CLASS3_TO_IDX = {c: i for i, c in enumerate(CLASSES_3)}
GROUP_NAMES = ("REAL_u0", "REAL_u1", "FAKE_u0", "FAKE_u1")


@dataclass(frozen=True)
class PairedAugParams:
    hflip: bool
    crop_top: int
    crop_left: int
    crop_h: int
    crop_w: int
    angle: float
    color_order: tuple[int, int, int, int]
    brightness: float
    contrast: float
    saturation: float
    hue: float


def sample_paired_aug_params(
    height: int = CROP_SIZE,
    width: int = CROP_SIZE,
    rng: np.random.Generator | None = None,
) -> PairedAugParams:
    """Sample ONE set of geometric and small colour jitter params to share across d and e."""
    if rng is None:
        rng = np.random.default_rng()

    hflip = bool(rng.random() < 0.5)

    # Scale-crop 0.85..1.0 with aspect ratio near 1.0
    area = float(height * width)
    target_area = area * float(rng.uniform(0.85, 1.0))
    log_ratio = (np.log(0.95), np.log(1.05))
    aspect = float(np.exp(rng.uniform(*log_ratio)))
    crop_w = max(1, min(width, int(round(np.sqrt(target_area * aspect)))))
    crop_h = max(1, min(height, int(round(np.sqrt(target_area / aspect)))))
    crop_top = int(rng.integers(0, height - crop_h + 1))
    crop_left = int(rng.integers(0, width - crop_w + 1))

    angle = float(rng.uniform(-5.0, 5.0))

    color_order = tuple(int(x) for x in rng.permutation(4))
    brightness = float(rng.uniform(0.9, 1.1))
    contrast = float(rng.uniform(0.9, 1.1))
    saturation = float(rng.uniform(0.9, 1.1))
    hue = float(rng.uniform(-0.02, 0.02))

    return PairedAugParams(
        hflip=hflip,
        crop_top=crop_top,
        crop_left=crop_left,
        crop_h=crop_h,
        crop_w=crop_w,
        angle=angle,
        color_order=color_order,
        brightness=brightness,
        contrast=contrast,
        saturation=saturation,
        hue=hue,
    )


def apply_paired_aug_to_pil(
    img: Image.Image,
    params: PairedAugParams,
    out_size: int = CROP_SIZE,
) -> torch.Tensor:
    """Apply sampled geometric + colour params to one PIL RGB image and return [0,1] float tensor (3,H,W)."""
    if params.hflip:
        img = TF.hflip(img)
    img = TF.resized_crop(
        img,
        top=params.crop_top,
        left=params.crop_left,
        height=params.crop_h,
        width=params.crop_w,
        size=[out_size, out_size],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    img = TF.rotate(img, angle=params.angle, interpolation=InterpolationMode.BILINEAR)

    for fn_id in params.color_order:
        if fn_id == 0:
            img = TF.adjust_brightness(img, params.brightness)
        elif fn_id == 1:
            img = TF.adjust_contrast(img, params.contrast)
        elif fn_id == 2:
            img = TF.adjust_saturation(img, params.saturation)
        elif fn_id == 3:
            img = TF.adjust_hue(img, params.hue)

    return TF.to_tensor(img)


class PairedTransform:
    """Apply identical geometric/colour transforms to (d, e), compute scaled r=e-d, and ImageNet-normalize."""

    def __init__(
        self,
        is_train: bool,
        out_size: int = CROP_SIZE,
        resid_scale: float = 5.0,
        seed: int | None = None,
    ) -> None:
        self.is_train = is_train
        self.out_size = out_size
        self.resid_scale = resid_scale
        self.rng = np.random.default_rng(seed) if seed is not None else None

    def __call__(
        self,
        d_rgb: np.ndarray,
        e_rgb: np.ndarray,
        include_residual: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        d_pil = Image.fromarray(d_rgb, mode="RGB")
        e_pil = Image.fromarray(e_rgb, mode="RGB")

        if self.is_train:
            params = sample_paired_aug_params(
                height=d_pil.height,
                width=d_pil.width,
                rng=self.rng,
            )
            d_01 = apply_paired_aug_to_pil(d_pil, params, out_size=self.out_size)
            e_01 = apply_paired_aug_to_pil(e_pil, params, out_size=self.out_size)
        else:
            if d_pil.size != (self.out_size, self.out_size):
                d_pil = TF.resize(d_pil, [self.out_size, self.out_size], interpolation=InterpolationMode.BILINEAR, antialias=True)
            if e_pil.size != (self.out_size, self.out_size):
                e_pil = TF.resize(e_pil, [self.out_size, self.out_size], interpolation=InterpolationMode.BILINEAR, antialias=True)
            d_01 = TF.to_tensor(d_pil)
            e_01 = TF.to_tensor(e_pil)

        r_scaled = torch.clamp((e_01 - d_01) * self.resid_scale, -1.0, 1.0) if include_residual else None
        d_norm = TF.normalize(d_01, mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))
        e_norm = TF.normalize(e_01, mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))
        return d_norm, e_norm, r_scaled


class PairDataset(Dataset):
    """Dataset returning (d, e, optional r, y, class3, group, severity) from v2 cache manifest."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: PairedTransform | None = None,
        include_residual: bool = True,
        root_dir: Path = PROJECT_ROOT,
        use_e2: bool = False,
    ) -> None:
        if "enh_ok" in df.columns:
            ok_mask = df["enh_ok"].astype(str).str.lower().isin(["true", "1"])
            if not ok_mask.all():
                raise ValueError("PairDataset received rows with enh_ok=False")

        self.df = df.reset_index(drop=True)
        self.transform = transform or PairedTransform(is_train=False)
        self.include_residual = include_residual
        self.root_dir = root_dir
        self.use_e2 = use_e2

        self.paths_d = self.df["path_d"].astype(str).tolist()
        e_col = "path_e2" if use_e2 else "path_e"
        self.paths_e = self.df[e_col].astype(str).tolist()
        self.video_ids = self.df["video_id"].astype(str).tolist()
        self.pair_ids = self.df["pair_id"].astype(str).tolist()
        self.severities = self.df["severity"].astype(str).tolist()
        self.u_vals = self.df["u"].astype(int).tolist()
        self.y_vals = [1 if str(lbl) == "FAKE" else 0 for lbl in self.df["label"].tolist()]
        self.class3_vals = [CLASS3_TO_IDX[str(c3)] for c3 in self.df["class3"].tolist()]
        self.group_vals = [(y * 2) + int(u) for y, u in zip(self.y_vals, self.u_vals)]

    def __len__(self) -> int:
        return len(self.y_vals)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        d_rgb = load_png_rgb(self.root_dir / self.paths_d[idx])
        e_rgb = load_png_rgb(self.root_dir / self.paths_e[idx])
        d_t, e_t, r_t = self.transform(d_rgb, e_rgb, include_residual=self.include_residual)

        sample: dict[str, Any] = {
            "d": d_t,
            "e": e_t,
            "y": torch.tensor(self.y_vals[idx], dtype=torch.float32),
            "class3": torch.tensor(self.class3_vals[idx], dtype=torch.long),
            "group": torch.tensor(self.group_vals[idx], dtype=torch.long),
            "u": torch.tensor(self.u_vals[idx], dtype=torch.long),
            "severity": self.severities[idx],
            "video_id": self.video_ids[idx],
            "pair_id": self.pair_ids[idx],
        }
        if r_t is not None:
            sample["r"] = r_t
        return sample


class GroupBalancedSampler(Sampler[int]):
    """Yields equal representation across the 4 (real/fake x u) groups each epoch."""

    def __init__(
        self,
        groups: list[int] | np.ndarray,
        num_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        self.groups = np.asarray(groups, dtype=np.int64)
        self.seed = int(seed)
        self.epoch = 0

        self.group_indices: dict[int, np.ndarray] = {}
        for g in sorted(set(self.groups.tolist())):
            self.group_indices[g] = np.where(self.groups == g)[0]

        if not self.group_indices:
            raise ValueError("GroupBalancedSampler requires at least one group")

        base_len = len(self.groups) if num_samples is None else int(num_samples)
        n_groups = len(self.group_indices)
        # Round up to a multiple of n_groups so all groups contribute identically
        self.per_group = max(1, (base_len + n_groups - 1) // n_groups)
        self.total_samples = self.per_group * n_groups

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.total_samples

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        per_group_draws: list[np.ndarray] = []

        for g, idxs in self.group_indices.items():
            chunks = []
            needed = self.per_group
            while needed > 0:
                perm = idxs.copy()
                rng.shuffle(perm)
                take = min(needed, len(perm))
                chunks.append(perm[:take])
                needed -= take
            per_group_draws.append(np.concatenate(chunks))

        # Interleave 1 sample per group per 4-tuple so every batch has balanced groups
        stacked = np.stack(per_group_draws, axis=1)
        rng.shuffle(stacked, axis=0)
        for row_idx in range(len(stacked)):
            rng.shuffle(stacked[row_idx])
        return iter(stacked.reshape(-1).tolist())


def default_num_workers() -> int:
    cpu = os.cpu_count() or 4
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                    if mem_gb <= 10.0:
                        return min(4, cpu)
                    break
    except OSError:
        pass
    return max(2, min(8, cpu // 2 if cpu > 8 else cpu))


def build_v2_dataloaders(
    cache_manifest: Path = Path("data/v2/cache/cache_manifest.csv"),
    batch_size: int = 16,
    num_workers: int | None = None,
    include_residual: bool = True,
    seed: int = 42,
    val_primary_only: bool = False,
) -> tuple[dict[str, DataLoader], dict[str, pd.DataFrame]]:
    """Build train/val/test DataLoaders from v2 cache_manifest.csv."""
    df = pd.read_csv(cache_manifest)
    if num_workers is None:
        num_workers = default_num_workers()

    split_dfs: dict[str, pd.DataFrame] = {}
    loaders: dict[str, DataLoader] = {}
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp].reset_index(drop=True)
        if sp in ("val", "test") and val_primary_only:
            sub = sub[(sub["severity"] == "mild") & (sub["u"].astype(int) == 0)].reset_index(drop=True)
        split_dfs[sp] = sub

        is_tr = sp == "train"
        ds = PairDataset(
            sub,
            transform=PairedTransform(is_train=is_tr),
            include_residual=include_residual,
        )
        sampler = GroupBalancedSampler(ds.group_vals, seed=seed) if is_tr else None
        loaders[sp] = DataLoader(
            ds,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(is_tr and num_workers > 0),
        )

    return loaders, split_dfs
