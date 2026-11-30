import pandas as pd, shutil, os
SRC = "/mnt/c/Users/mstra/Downloads/ff23"   # edit this
DST = "data/raw/ff_c23"
m = pd.read_csv("manifest.csv")
sizes = pd.concat([pd.read_csv("Deepfakes.csv"), pd.read_csv("original.csv")]).set_index("File Path")["File Size(MB)"]
copied = skipped = missing = bad = 0
for p in m.path:
    s, d = os.path.join(SRC, p), os.path.join(DST, p)
    if os.path.exists(d): skipped += 1; continue
    if not os.path.exists(s): missing += 1; continue
    mb = os.path.getsize(s) / 1e6
    if abs(mb - sizes[p]) > max(0.05, 0.03 * sizes[p]) and abs(os.path.getsize(s) / 2**20 - sizes[p]) > max(0.05, 0.03 * sizes[p]):
        bad += 1; print("size mismatch:", p, round(mb, 2), "vs", sizes[p]); continue
    os.makedirs(os.path.dirname(d), exist_ok=True)
    shutil.copy2(s, d); copied += 1
print(dict(copied=copied, skipped=skipped, missing=missing, size_mismatch=bad))