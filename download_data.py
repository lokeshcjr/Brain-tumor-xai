"""Step 1: download the Cheng brain-tumour dataset from Figshare, verify it, and unzip it.

Run:  python download_data.py
Safe to re-run: finished files are skipped, interrupted downloads resume.
"""
import hashlib, json, shutil, subprocess, urllib.error, urllib.request, zipfile
from pathlib import Path

ARTICLE_API = "https://api.figshare.com/v2/articles/1512427"   # DOI 10.6084/m9.figshare.1512427
ROOT = Path.home() / "brain_tumor_xai"
RAW = ROOT / "data" / "raw"
MAT = ROOT / "data" / "mat"
RAW.mkdir(parents=True, exist_ok=True)
MAT.mkdir(parents=True, exist_ok=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest, size):
    have = dest.stat().st_size if dest.exists() else 0
    if size and have == size:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    if 0 < have < (size or 1 << 62):
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as r:
        resumed = r.status == 206
        mode = "ab" if resumed else "wb"
        done = have if resumed else 0
        with open(dest, mode) as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if size:
                    print(f"\r  {dest.name}: {done/1e6:7.1f} / {size/1e6:.1f} MB", end="", flush=True)
    print()


print("Fetching file list from Figshare ...")
with urllib.request.urlopen(ARTICLE_API, timeout=60) as r:
    info = json.load(r)
print("Title:", info.get("title"), "| version:", info.get("version"), "| license:", info.get("license", {}).get("name"))
files = info["files"]
for fi in files:
    print(f"  - {fi['name']}  ({fi['size']/1e6:.1f} MB)")

def download_any(url, dest, size):
    if dest.exists() and size and dest.stat().st_size == size:
        return
    try:
        download(url, dest, size)
    except (urllib.error.HTTPError, urllib.error.URLError) as e:
        print(f"  urllib failed ({e}); trying curl/wget ...")
        if shutil.which("curl"):
            cmd = ["curl", "-L", "--fail", "-C", "-", "-A", "Mozilla/5.0", "-o", str(dest), url]
        elif shutil.which("wget"):
            cmd = ["wget", "-c", "-U", "Mozilla/5.0", "-O", str(dest), url]
        else:
            raise SystemExit("Neither curl nor wget found. Download the files in your browser instead.")
        if subprocess.run(cmd).returncode != 0:
            raise SystemExit(f"Download failed for {dest.name}. Use the browser method and put the file in {RAW}")


for fi in files:
    dest = RAW / fi["name"]
    print("Downloading", fi["name"])
    download_any(fi["download_url"], dest, fi["size"])
    want = fi.get("computed_md5") or fi.get("supplied_md5")
    got = md5(dest)
    ok = (want == got) if want else None
    print("  md5:", "OK" if ok else ("MISMATCH - delete the file and re-run" if ok is False else "no reference hash"))

for z in sorted(RAW.glob("*.zip")):
    print("Unzipping", z.name)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(MAT)

mats = sorted(MAT.rglob("*.mat"))
print(f"\n.mat files found: {len(mats)}   (expected 3064)")
if mats:
    import h5py
    try:
        with h5py.File(mats[0], "r") as f:
            g = f["cjdata"]
            print("First file:", mats[0].name)
            for k in g.keys():
                print(f"  {k}: shape={g[k].shape} dtype={g[k].dtype}")
    except OSError:
        print("Not an HDF5 .mat file; tell me this message.")
print("\nData folder:", MAT)
