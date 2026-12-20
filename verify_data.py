"""Unzip everything in data/raw (handles a zip-inside-zip) and verify the dataset. No internet needed."""
import zipfile
from pathlib import Path

ROOT = Path.home() / "brain_tumor_xai"
RAW, MAT = ROOT / "data" / "raw", ROOT / "data" / "mat"
MAT.mkdir(parents=True, exist_ok=True)

zips = sorted(RAW.rglob("*.zip"))
print("Zip files found in raw:", [z.name for z in zips] or "NONE")
seen = set()
while zips:
    z = zips.pop(0)
    if z in seen:
        continue
    seen.add(z)
    print("Extracting", z.name)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(MAT)
    zips += [p for p in MAT.rglob("*.zip") if p not in seen]   # nested zips

mats = sorted(p for p in MAT.rglob("*.mat") if p.name.lower() != "cvind.mat")
print(f"\nSlice .mat files: {len(mats)}   (expected 3064)")
print("cvind.mat present:", any(MAT.rglob("cvind.mat")) or any(RAW.rglob("cvind.mat")))
if mats:
    import h5py
    with h5py.File(mats[0], "r") as f:
        g = f["cjdata"]
        print("First file:", mats[0].name)
        for k in g.keys():
            print(f"  {k}: shape={g[k].shape} dtype={g[k].dtype}")
print("Data folder:", MAT)
