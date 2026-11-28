"""Build the 3-class dataset table (REAL, ENHANCED-REAL, FAKE) from metadata_enh2.csv.

Reuses the existing train/valid/test splits from metadata_enh2.csv without altering them.
Saves data/image/outputs/dataset.csv with columns:
    image_id, orig_path, split, source_label, label, x_version, x_path, x_enh_path
"""

from pathlib import Path

import pandas as pd

try:
    from .config import OUTPUT_ROOT, PROJECT_ROOT
    from .enhance import resolve_project_path
except ImportError:
    from config import OUTPUT_ROOT, PROJECT_ROOT
    from enhance import resolve_project_path

SEED = 42


def to_rel_posix(raw_path: str) -> str:
    return resolve_project_path(raw_path).relative_to(PROJECT_ROOT).as_posix()


def main() -> None:
    in_csv = OUTPUT_ROOT / "metadata_enh2.csv"
    out_csv = OUTPUT_ROOT / "dataset.csv"

    df = pd.read_csv(in_csv, dtype={"image_id": str})
    rows: list[dict] = []

    # REAL -> degraded (X=deg, enhance(X)=enh)
    # ENHANCED-REAL -> enhanced (X=enh, enhance(X)=enh2)
    real_df = df[df["source_label"] == "real"]
    for r in real_df.itertuples(index=False):
        orig = to_rel_posix(r.orig_path)
        deg = to_rel_posix(r.deg_path)
        enh = to_rel_posix(r.enh_path)
        enh2 = to_rel_posix(r.enh2_path)

        rows.append(
            {
                "image_id": r.image_id,
                "orig_path": orig,
                "split": r.split,
                "source_label": r.source_label,
                "label": "REAL",
                "x_version": "deg",
                "x_path": deg,
                "x_enh_path": enh,
            }
        )
        rows.append(
            {
                "image_id": r.image_id,
                "orig_path": orig,
                "split": r.split,
                "source_label": r.source_label,
                "label": "ENHANCED-REAL",
                "x_version": "enh",
                "x_path": enh,
                "x_enh_path": enh2,
            }
        )

    # FAKE -> equal mix of degraded and enhanced within each split
    fake_df = df[df["source_label"] == "fake"]
    for split, grp in fake_df.groupby("split", sort=False):
        shuffled = grp.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        half = len(shuffled) // 2
        for idx, r in enumerate(shuffled.itertuples(index=False)):
            orig = to_rel_posix(r.orig_path)
            if idx < half:
                x_ver = "deg"
                x_path = to_rel_posix(r.deg_path)
                x_enh_path = to_rel_posix(r.enh_path)
            else:
                x_ver = "enh"
                x_path = to_rel_posix(r.enh_path)
                x_enh_path = to_rel_posix(r.enh2_path)

            rows.append(
                {
                    "image_id": r.image_id,
                    "orig_path": orig,
                    "split": split,
                    "source_label": r.source_label,
                    "label": "FAKE",
                    "x_version": x_ver,
                    "x_path": x_path,
                    "x_enh_path": x_enh_path,
                }
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)

    # Verification
    id_splits = out_df.groupby("image_id")["split"].nunique()
    orig_splits = out_df.groupby("orig_path")["split"].nunique()
    leaked_ids = int((id_splits > 1).sum())
    leaked_orig = int((orig_splits > 1).sum())
    missing_x = sum(not (PROJECT_ROOT / p).is_file() for p in out_df["x_path"])
    missing_x_enh = sum(not (PROJECT_ROOT / p).is_file() for p in out_df["x_enh_path"])

    assert leaked_ids == 0 and leaked_orig == 0, (
        f"Split leakage detected: ids={leaked_ids}, orig_paths={leaked_orig}"
    )
    assert missing_x == 0 and missing_x_enh == 0, (
        f"Missing files: x_path={missing_x}, x_enh_path={missing_x_enh}"
    )

    print(f"Saved: {out_csv.relative_to(PROJECT_ROOT)} ({len(out_df)} rows)")
    print("\nCounts per class and split:")
    print(out_df.groupby(["split", "label"]).size().unstack(fill_value=0)[["REAL", "ENHANCED-REAL", "FAKE"]])
    print("\nFAKE mix (x_version) per split:")
    print(out_df[out_df["label"] == "FAKE"].groupby(["split", "x_version"]).size().unstack(fill_value=0))
    print(f"\nLeakage check -> source images in >1 split: image_id={leaked_ids}, orig_path={leaked_orig}")
    print(f"File check -> missing x_path={missing_x}, missing x_enh_path={missing_x_enh}")


if __name__ == "__main__":
    main()
