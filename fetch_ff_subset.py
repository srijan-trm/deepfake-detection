"""
Pick a small, split-safe subset of FF++ (c23, Kaggle xdxd003/ff-c23) and download
only those files.

Why pairs: fake 000_003 uses identities 000 and 003, and 003_000 also exists.
We pick whole pairs, so both identities and both fakes always land in the same
split. That prevents identity leakage between train / val / test.

Usage:
  python fetch_ff_subset.py --pairs 100 --dry-run         # just write manifest.csv
  python fetch_ff_subset.py --pairs 100 --limit 2         # test download of 2 files
  python fetch_ff_subset.py --pairs 100                   # download everything
  python fetch_ff_subset.py --pairs 100 --prefix FF++/    # if files sit in a subfolder
Needs: pip install kaggle pandas, and your Kaggle API token set up.
"""
import argparse, random, subprocess, zipfile
from pathlib import Path
import pandas as pd

DATASET = "xdxd003/ff-c23"

ap = argparse.ArgumentParser()
ap.add_argument("--fake-csv", default="Deepfakes.csv")
ap.add_argument("--real-csv", default="original.csv")
ap.add_argument("--pairs", type=int, default=100)   # 100 pairs = 200 real + 200 fake
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="data/raw/ff_c23")
ap.add_argument("--prefix", default="", help="folder inside the Kaggle dataset, if any")
ap.add_argument("--limit", type=int, default=0, help="download only the first N files (test)")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

fake = pd.read_csv(a.fake_csv)
real = pd.read_csv(a.real_csv)
ids = fake["File Path"].str.extract(r"/(\d+)_(\d+)\.mp4").astype(int)
pairs = sorted({tuple(sorted(p)) for p in zip(ids[0], ids[1])})

rng = random.Random(a.seed)
rng.shuffle(pairs)
pairs = pairs[: a.pairs]

n_train = int(0.7 * len(pairs)); n_val = int(0.15 * len(pairs))
def split_of(i):
    return "train" if i < n_train else "val" if i < n_train + n_val else "test"

rows = []
for i, (x, y) in enumerate(pairs):
    sp = split_of(i)
    for p in (f"original/{x:03d}.mp4", f"original/{y:03d}.mp4"):
        rows.append((p, "REAL", sp, f"{x:03d}-{y:03d}"))
    for p in (f"Deepfakes/{x:03d}_{y:03d}.mp4", f"Deepfakes/{y:03d}_{x:03d}.mp4"):
        rows.append((p, "FAKE", sp, f"{x:03d}-{y:03d}"))

man = pd.DataFrame(rows, columns=["path", "label", "split", "pair_id"])
sizes = pd.concat([fake, real]).set_index("File Path")["File Size(MB)"]
man["size_mb"] = man["path"].map(sizes)
Path(a.out).mkdir(parents=True, exist_ok=True)
man.to_csv("manifest.csv", index=False)
print(man.groupby(["split", "label"]).size().unstack())
print(f"total {len(man)} files, about {man.size_mb.sum():.0f} MB")

if a.dry_run:
    raise SystemExit

todo = man["path"].tolist()
if a.limit:
    todo = todo[: a.limit]
import shutil
tmp = Path(a.out) / "_tmp"
for p in todo:
    dest = Path(a.out) / p
    if dest.exists():
        continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    # Kaggle keeps the dataset's folder path, so download to a scratch folder
    subprocess.run(["kaggle", "datasets", "download", "-d", DATASET,
                    "-f", a.prefix + p, "-p", str(tmp)], check=True)
    for z in list(tmp.rglob("*.zip")):          # Kaggle sometimes zips single files
        zipfile.ZipFile(z).extractall(z.parent)
        z.unlink()
    found = list(tmp.rglob(Path(p).name))
    if not found:
        raise SystemExit(f"download of {p} produced no file; check --prefix")
    shutil.move(str(found[0]), str(dest))
    shutil.rmtree(tmp, ignore_errors=True)
    print("ok", p)