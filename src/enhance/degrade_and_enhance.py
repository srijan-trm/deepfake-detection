"""Video pipeline: variant e degrade + two-pass GFPGAN enhancement + identity logging.

Reads data/faces/index.csv and manifest.csv (splits are read ONLY from manifest.csv).
Variant e settings:
  - Mild degradation: blur_ksize=(3, 3), blur_sigma=0.75, scale_factor=0.75, jpeg_quality=65
  - GFPGANv1.4: has_aligned=False, paste_back=True, weight=0.3
    * enh  receives deg
    * enh2 receives enh

Logs:
  - data/enhanced/no_face.txt       : crops where GFPGAN detected no face (restored_img is None)
  - data/enhanced/low_identity.txt  : crops where ArcFace cosine vs source < 0.85
  - data/enhanced/identity_scores.csv: ArcFace cosine(source, enh) and cosine(source, enh2)

Resumable per crop (if deg, enh, enh2, and identity score row already exist).
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from facexlib.recognition import init_recognition_model
from gfpgan import GFPGANer
from tqdm import tqdm

from src.image_pipeline.config import GFPGAN_MODEL_PATH, PROJECT_ROOT
from src.image_pipeline.degrade import degrade


SEED = 42
DEG_PARAMS = dict(blur_ksize=(3, 3), blur_sigma=0.75, scale_factor=0.75, jpeg_quality=65)
GFPGAN_WEIGHT = 0.3
IDENTITY_THRESHOLD = 0.85


def enhance_unaligned_face(restorer: GFPGANer, img: np.ndarray, weight: float = GFPGAN_WEIGHT) -> tuple[np.ndarray, bool]:
    """Run GFPGAN with has_aligned=False, paste_back=True, weight=0.3. Returns (img, face_detected)."""
    h, w = img.shape[:2]
    _, _, restored_img = restorer.enhance(img, has_aligned=False, paste_back=True, weight=weight)
    if restored_img is None:
        return img.copy(), False
    if restored_img.shape[:2] != (h, w):
        restored_img = cv2.resize(restored_img, (w, h), interpolation=cv2.INTER_LANCZOS4)
    return restored_img, True


@torch.no_grad()
def arcface_embedding(rec_model: torch.nn.Module, img_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).sub(0.5).div(0.5).unsqueeze(0).to(device)
    return F.normalize(rec_model(t), dim=1)


def build_three_class_table(df: pd.DataFrame, out_dir: Path, seed: int = SEED) -> pd.DataFrame:
    """Build 3-class table (REAL, ENHANCED-REAL, FAKE) with equal deg/enh mix per FAKE video."""
    rows: list[dict] = []

    for r in df[df["label"] == "REAL"].itertuples(index=False):
        fname = Path(str(r.crop_path)).name
        deg_p = (out_dir / "deg" / str(r.split) / "REAL" / fname).as_posix()
        enh_p = (out_dir / "enh" / str(r.split) / "REAL" / fname).as_posix()
        enh2_p = (out_dir / "enh2" / str(r.split) / "REAL" / fname).as_posix()

        base = {
            "crop_id": Path(fname).stem,
            "video": str(r.video),
            "pair_id": str(r.pair_id),
            "frame_idx": int(r.frame_idx),
            "split": str(r.split),
            "source_label": "REAL",
        }
        rows.append({**base, "label": "REAL", "x_version": "deg", "x_path": deg_p, "x_enh_path": enh_p})
        rows.append({**base, "label": "ENHANCED-REAL", "x_version": "enh", "x_path": enh_p, "x_enh_path": enh2_p})

    fake_df = df[df["label"] == "FAKE"]
    for idx_v, (video, grp) in enumerate(fake_df.groupby("video", sort=False)):
        shuffled = grp.sample(frac=1.0, random_state=seed + idx_v).reset_index(drop=True)
        half = len(shuffled) // 2
        for i, r in enumerate(shuffled.itertuples(index=False)):
            fname = Path(str(r.crop_path)).name
            deg_p = (out_dir / "deg" / str(r.split) / "FAKE" / fname).as_posix()
            enh_p = (out_dir / "enh" / str(r.split) / "FAKE" / fname).as_posix()
            enh2_p = (out_dir / "enh2" / str(r.split) / "FAKE" / fname).as_posix()

            if i < half:
                x_ver, x_path, x_enh_path = "deg", deg_p, enh_p
            else:
                x_ver, x_path, x_enh_path = "enh", enh_p, enh2_p

            rows.append(
                {
                    "crop_id": Path(fname).stem,
                    "video": str(video),
                    "pair_id": str(r.pair_id),
                    "frame_idx": int(r.frame_idx),
                    "split": str(r.split),
                    "source_label": "FAKE",
                    "label": "FAKE",
                    "x_version": x_ver,
                    "x_path": x_path,
                    "x_enh_path": x_enh_path,
                }
            )

    return pd.DataFrame(rows)


def sync_enhanced_splits(
    index_df: pd.DataFrame,
    out_dir: Path,
    scores_csv: Path,
) -> pd.DataFrame:
    """Sync existing enhanced files (deg/enh/enh2) and identity_scores.csv with updated splits."""
    if not scores_csv.exists() or scores_csv.stat().st_size == 0:
        return pd.DataFrame(columns=["crop_path", "split", "label", "cos_enh", "cos_enh2"])

    prev = pd.read_csv(scores_csv)
    index_lookup = {
        (Path(str(r.crop_path)).name, str(r.label)): (str(r.crop_path), str(r.split))
        for r in index_df.itertuples(index=False)
    }

    moved_rows = 0
    for i in range(len(prev)):
        old_crop_path = str(prev.at[i, "crop_path"])
        old_split = str(prev.at[i, "split"])
        label = str(prev.at[i, "label"])
        fname = Path(old_crop_path).name

        target = index_lookup.get((fname, label))
        if target is None:
            continue
        new_crop_path, new_split = target
        if old_split != new_split or old_crop_path != new_crop_path:
            for ver in ("deg", "enh", "enh2"):
                old_file = out_dir / ver / old_split / label / fname
                new_file = out_dir / ver / new_split / label / fname
                if old_file.exists() and not new_file.exists():
                    new_file.parent.mkdir(parents=True, exist_ok=True)
                    old_file.rename(new_file)
            prev.at[i, "crop_path"] = new_crop_path
            prev.at[i, "split"] = new_split
            moved_rows += 1

    if moved_rows > 0:
        prev.to_csv(scores_csv, index=False)
        print(f"Synced {moved_rows} existing enhanced crop rows/files to updated manifest splits.")

    return prev


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Degrade and two-pass GFPGAN enhance video face crops (variant e).")
    ap.add_argument("--index", type=Path, default=Path("data/faces/index.csv"))
    ap.add_argument("--manifest", type=Path, default=Path("manifest.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/enhanced"))
    ap.add_argument("--limit", type=int, default=0, help="Process at most N pending crops (0 = all)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    index_df = pd.read_csv(args.index)
    manifest_df = pd.read_csv(args.manifest)

    split_map = manifest_df.set_index("path")["split"].to_dict()
    index_df["split"] = index_df["video"].map(split_map)
    if index_df["split"].isna().any():
        raise SystemExit("Some videos in index.csv were not found in manifest.csv")

    os.chdir(PROJECT_ROOT)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scores_csv = args.out_dir / "identity_scores.csv"
    no_face_txt = args.out_dir / "no_face.txt"
    low_id_txt = args.out_dir / "low_identity.txt"

    prev_scores = sync_enhanced_splits(index_df, args.out_dir, scores_csv)
    scored_keys: set[str] = set(prev_scores["crop_path"].astype(str)) if len(prev_scores) > 0 else set()

    def is_crop_done(r) -> bool:
        fname = Path(str(r.crop_path)).name
        split = str(r.split)
        label = str(r.label)
        return (
            (args.out_dir / "deg" / split / label / fname).is_file()
            and (args.out_dir / "enh" / split / label / fname).is_file()
            and (args.out_dir / "enh2" / split / label / fname).is_file()
            and str(r.crop_path) in scored_keys
        )

    done_mask = [is_crop_done(r) for r in index_df.itertuples(index=False)]
    pending_df = index_df[~pd.Series(done_mask, index=index_df.index)].reset_index(drop=True)
    total_pending = len(pending_df)
    work_df = pending_df.iloc[: args.limit].copy() if args.limit > 0 else pending_df.copy()

    print(
        f"Index crops: {len(index_df)} | Already done: {len(index_df) - total_pending} | "
        f"Remaining: {total_pending} | To process now: {len(work_df)}"
    )

    restorer: GFPGANer | None = None
    rec_model: torch.nn.Module | None = None

    write_scores_hdr = not scores_csv.exists() or scores_csv.stat().st_size == 0
    processed = 0
    skipped = len(index_df) - total_pending
    t0 = time.time()

    if len(work_df) > 0:
        with (
            scores_csv.open("a", newline="", encoding="utf-8") as sf,
            no_face_txt.open("a", encoding="utf-8") as nf,
            low_id_txt.open("a", encoding="utf-8") as lf,
        ):
            sw = csv.DictWriter(sf, fieldnames=["crop_path", "split", "label", "cos_enh", "cos_enh2"])
            if write_scores_hdr:
                sw.writeheader()
                sf.flush()

            for r in tqdm(work_df.itertuples(index=False), total=len(work_df), desc="Variant e (deg+enh+enh2)"):
                src_path = Path(str(r.crop_path))
                fname = src_path.name
                split = str(r.split)
                label = str(r.label)

                deg_path = args.out_dir / "deg" / split / label / fname
                enh_path = args.out_dir / "enh" / split / label / fname
                enh2_path = args.out_dir / "enh2" / split / label / fname

                src_img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
                if src_img is None:
                    raise RuntimeError(f"Failed to read {src_path}")

                if not deg_path.is_file():
                    deg_img = degrade(src_img, **DEG_PARAMS)
                    deg_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(deg_path), deg_img)
                else:
                    deg_img = cv2.imread(str(deg_path), cv2.IMREAD_COLOR)

                if restorer is None:
                    restorer = GFPGANer(
                        model_path=str(GFPGAN_MODEL_PATH),
                        upscale=1,
                        arch="clean",
                        channel_multiplier=2,
                        bg_upsampler=None,
                        device=device,
                    )
                if rec_model is None:
                    rec_model = init_recognition_model("arcface", device=device)
                    rec_model.eval()

                if not enh_path.is_file():
                    enh_img, ok1 = enhance_unaligned_face(restorer, deg_img)
                    enh_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(enh_path), enh_img)
                    if not ok1:
                        nf.write(f"{r.crop_path}\t{label}\tenh\n")
                        nf.flush()
                else:
                    enh_img = cv2.imread(str(enh_path), cv2.IMREAD_COLOR)

                if not enh2_path.is_file():
                    enh2_img, ok2 = enhance_unaligned_face(restorer, enh_img)
                    enh2_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(enh2_path), enh2_img)
                    if not ok2:
                        nf.write(f"{r.crop_path}\t{label}\tenh2\n")
                        nf.flush()
                else:
                    enh2_img = cv2.imread(str(enh2_path), cv2.IMREAD_COLOR)

                if str(r.crop_path) not in scored_keys:
                    src_emb = arcface_embedding(rec_model, src_img, device)
                    cos1 = float((src_emb * arcface_embedding(rec_model, enh_img, device)).sum().item())
                    cos2 = float((src_emb * arcface_embedding(rec_model, enh2_img, device)).sum().item())
                    sw.writerow(
                        {
                            "crop_path": str(r.crop_path),
                            "split": split,
                            "label": label,
                            "cos_enh": round(cos1, 5),
                            "cos_enh2": round(cos2, 5),
                        }
                    )
                    sf.flush()
                    scored_keys.add(str(r.crop_path))

                    if cos1 < IDENTITY_THRESHOLD or cos2 < IDENTITY_THRESHOLD:
                        lf.write(f"{r.crop_path}\t{label}\tcos_enh={cos1:.4f}\tcos_enh2={cos2:.4f}\n")
                        lf.flush()

                processed += 1

    elapsed = time.time() - t0
    print(f"Finished: {processed} processed, {skipped} already done in {elapsed:.2f}s")
    if args.limit > 0 and processed > 0 and total_pending > processed:
        per_crop = elapsed / processed
        est_total = per_crop * total_pending
        est_remaining = per_crop * (total_pending - processed)
        print(
            f"Timing: {elapsed:.2f}s for {processed} new crops ({per_crop:.3f}s/crop) | "
            f"Estimated total for {total_pending} new crops: {est_total/60:.2f} min "
            f"(remaining {total_pending - processed}: {est_remaining/60:.2f} min)"
        )

    if args.limit == 0 or total_pending <= len(work_df):
        dataset_df = build_three_class_table(index_df, args.out_dir)
        scores_df = pd.read_csv(scores_csv)
        scores_df["crop_id"] = scores_df["crop_path"].apply(lambda p: Path(str(p)).stem)
        scores_df["source_label"] = scores_df["label"]
        dataset_df = dataset_df.merge(
            scores_df[["crop_id", "split", "source_label", "cos_enh2"]],
            on=["crop_id", "split", "source_label"],
            how="left",
            validate="many_to_one",
        )
        if dataset_df["cos_enh2"].isna().any():
            raise SystemExit("Missing identity scores for some dataset rows")
        dataset_df["low_id"] = dataset_df["cos_enh2"] < IDENTITY_THRESHOLD
        dataset_df = dataset_df.drop(columns=["cos_enh2"])

        out_csv = args.out_dir / "dataset.csv"
        dataset_df.to_csv(out_csv, index=False)
        print(f"Saved 3-class table: {out_csv} ({len(dataset_df)} rows)")


if __name__ == "__main__":
    main()
