"""Step 7a: load BRISC, convert it to our 224x224 format, and AUDIT overlap with the Cheng slices we trained on.

    python external_audit.py            (about 5-10 minutes, CPU only)

BRISC was built from a Kaggle collection that includes Cheng's dataset, so some BRISC images may be our training data.
For every BRISC tumour image this finds the most similar Cheng slice (Pearson correlation of small thumbnails, also
trying mirrored copies) and saves:
  data/external/brisc_processed/brisc_224.npz    images + masks in the same format as our training data
  data/external/brisc_processed/audit.csv        best match and correlation for every BRISC image
  data/external/brisc_processed/audit_pairs.png  BRISC image | its best Cheng match, from most to least similar
LOOK AT audit_pairs.png: it shows where 'same image' turns into 'just a similar-looking head'.
Calibration: the same statistic is computed for Cheng slices against OTHER Cheng patients, which tells us how high a
correlation can get between genuinely different people.
"""
import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0, help="smoke test: only N BRISC images")
a = ap.parse_args()

ROOT = Path(os.environ.get("BT_ROOT", Path.home() / "brain_tumor_xai"))
EXT = ROOT / "data" / "external"
OUT = EXT / "brisc_processed"
OUT.mkdir(parents=True, exist_ok=True)
IMG = 224
CODE = {"me": 0, "gl": 1, "pi": 2}                       # our class order: meningioma, glioma, pituitary
NAMES = ["meningioma", "glioma", "pituitary"]
PLANES = {"ax": "axial", "co": "coronal", "sa": "sagittal"}

# ---------------- find and pair images with masks ----------------
seg = next((p for p in EXT.rglob("segmentation_task") if p.is_dir()), None)
if seg is None:
    raise SystemExit(f"segmentation_task folder not found under {EXT}")
files = {}
for p in seg.rglob("*"):
    if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
        files.setdefault(p.stem, {})["mask" if p.suffix.lower() == ".png" else "img"] = p
items, skipped = [], 0
for stem, d in sorted(files.items()):
    parts = stem.split("_")
    if "img" in d and "mask" in d and len(parts) >= 6 and parts[0] == "brisc2025" and parts[3] in CODE:
        items.append((stem, parts[1], CODE[parts[3]], PLANES.get(parts[4], parts[4]), d["img"], d["mask"]))
    else:
        skipped += 1
if a.limit:
    items = items[: a.limit]
print(f"BRISC tumour images with masks: {len(items)}   (skipped files without a pair or tumour code: {skipped})")


def to_224(img, msk):
    lo, hi = float(img.min()), float(img.max())
    u8 = np.rint((img - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
    im = np.asarray(Image.fromarray(u8).resize((IMG, IMG), Image.Resampling.BILINEAR))
    mm = Image.fromarray((msk > 0).astype(np.uint8) * 255).resize((IMG, IMG), Image.Resampling.BILINEAR)
    return im, (np.asarray(mm) > 127).astype(np.uint8)


X = np.zeros((len(items), IMG, IMG), np.uint8)
M = np.zeros((len(items), IMG, IMG), np.uint8)
for i, (stem, split, y, plane, pi_, pm) in enumerate(items):
    X[i], M[i] = to_224(np.asarray(Image.open(pi_).convert("L"), dtype=np.float32), np.asarray(Image.open(pm).convert("L")))
    if (i + 1) % 1000 == 0:
        print(f"  loaded {i+1}/{len(items)}", flush=True)
meta = pd.DataFrame({"stem": [t[0] for t in items], "split": [t[1] for t in items], "y": [t[2] for t in items],
                     "class_name": [NAMES[t[2]] for t in items], "plane": [t[3] for t in items]})
meta["mask_frac"] = M.reshape(len(M), -1).mean(1)
print("empty masks:", int((meta.mask_frac == 0).sum()), "| class counts:", meta.class_name.value_counts().to_dict())
np.savez_compressed(OUT / "brisc_224.npz", X=X, M=M, y=meta.y.to_numpy().astype("int32"), stem=meta.stem.to_numpy())

# ---------------- overlap audit against Cheng ----------------
cheng = np.load(ROOT / "data" / "processed" / "dataset_224.npz", allow_pickle=True)
CX = cheng["X"]
csplit = pd.read_csv(ROOT / "data" / "processed" / "splits.csv", dtype={"sample_id": str, "patient_id": str})
cpat, csid = csplit.patient_id.to_numpy(), csplit.sample_id.to_numpy()


def hp56(Xs):
    """224 -> 56x56 and remove the smooth part (head outline, overall brightness): only fine anatomical detail is left."""
    n = len(Xs)
    t = Xs.astype(np.float32).reshape(n, 56, 4, 56, 4).mean((2, 4))
    return t - gaussian_filter(t, sigma=(0, 3, 3))


def zflat(a):
    a = a.reshape(len(a), -1)
    a = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-6)
    return a / np.sqrt(a.shape[1])


# Stage 1 retrieves the K most similar candidates (28x28 detail maps, original and mirrored Cheng copies).
# Stage 2 compares the central 44x44 of the 56x56 detail maps and searches small shifts (+-4 px at 56x56, about
# +-16 px at 224x224) and zooms (-20% to +24%, 2% steps), because the BRISC curation resized images and adjusted borders.
# The statistic is the best Pearson correlation found.
SCALES = tuple(float(v) for v in np.round(np.arange(0.80, 1.245, 0.02), 2))      # zoom range -20% .. +24% in 2% steps
CH = np.concatenate([hp56(CX), hp56(CX[:, :, ::-1])])                              # (2N, 56, 56)
CAND28 = zflat(CH.reshape(len(CH), 28, 2, 28, 2).mean((2, 4)))
NC = len(CX)
K = 20


def rescale(a, s):
    """Zoom a 56x56 map about its centre by factor s, then centre-crop or zero-pad back to 56x56."""
    if s == 1.0:
        return a
    z = zoom(a, s, order=1)
    out = np.zeros((56, 56), np.float32)
    n = z.shape[0]
    if n >= 56:
        o = (n - 56) // 2
        out[:] = z[o:o + 56, o:o + 56]
    else:
        o = (56 - n) // 2
        out[o:o + n, o:o + n] = z
    return out


def refine(qs, cands):
    """qs: the query at every zoom, shape (S, 56, 56).  Returns the best correlation over candidates, zooms, shifts."""
    q = qs[:, 6:50, 6:50]
    qz = (q - q.mean((1, 2), keepdims=True)) / (q.std((1, 2), keepdims=True) + 1e-6)
    best, besti = -1.0, 0
    for j, c in enumerate(cands):
        w = np.lib.stride_tricks.sliding_window_view(c, (44, 44))[2:11, 2:11]          # 9 x 9 shifts
        m, sd = w.mean((2, 3), keepdims=True), w.std((2, 3), keepdims=True) + 1e-6
        r = np.einsum("ijkl,skl->sij", (w - m) / sd, qz).max() / (44 * 44)
        if r > best:
            best, besti = float(r), j
    return best, besti


def best_match(queries, same_patient_of=None):
    q56 = hp56(queries)
    corr, idx = np.zeros(len(queries)), np.zeros(len(queries), int)
    for lo in range(0, len(queries), 500):
        sl = slice(lo, min(lo + 500, len(queries)))
        qs = np.stack([np.stack([rescale(q, s) for s in SCALES]) for q in q56[sl]])      # (B, S, 56, 56)
        sim = np.full((qs.shape[0], len(CAND28)), -9.0, np.float32)
        for k in range(len(SCALES)):
            q28 = zflat(qs[:, k].reshape(len(qs), 28, 2, 28, 2).mean((2, 4)))
            sim = np.maximum(sim, q28 @ CAND28.T)
        if same_patient_of is not None:
            for r, qi in enumerate(range(sl.start, sl.stop)):
                sim[r, np.tile(cpat == cpat[same_patient_of[qi]], 2)] = -9
        top = np.argpartition(-sim, K, axis=1)[:, :K]
        for r, qi in enumerate(range(sl.start, sl.stop)):
            c, j = refine(qs[r], CH[top[r]])
            corr[qi], idx[qi] = c, top[r][j]
    return corr, idx


rng = np.random.default_rng(0)
null_idx = rng.choice(NC, min(600, NC), replace=False)
null_corr, _ = best_match(CX[null_idx], same_patient_of=null_idx)
q = {p: float(np.percentile(null_corr, p)) for p in (50, 90, 99, 99.9)}
print("\nCALIBRATION  Cheng slice vs. the most similar slice of a DIFFERENT Cheng patient:")
print("  correlation percentiles " + ", ".join(f"p{p}={v:.3f}" for p, v in q.items()) + f", max={null_corr.max():.3f}")
print("  (a BRISC image above the calibration maximum is very unlikely to be a merely similar-looking head)")

bc, bidx = best_match(X)
bi, bf = bidx % NC, bidx >= NC
audit = meta[["stem", "split", "class_name", "plane"]].copy()
audit["best_corr"] = bc
audit["best_cheng_sample"] = csid[bi]
audit["mirrored"] = bf
audit.to_csv(OUT / "audit.csv", index=False)
print("\nBRISC images by best correlation with a Cheng slice (images at or above each level):")
rows = []
for t in sorted(set([0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, round(float(null_corr.max()), 3)])):
    sub = audit[audit.best_corr >= t]
    rows.append({"threshold": t, "images": len(sub), "share": round(len(sub) / len(audit), 3),
                 **{n: int((sub.class_name == n).sum()) for n in NAMES}})
print(pd.DataFrame(rows).to_string(index=False))

# ---------------- picture: most to least similar pairs ----------------
order = np.argsort(-bc)
picks = [order[min(int(f * (len(order) - 1)), len(order) - 1)] for f in
         [0, .01, .02, .04, .07, .10, .15, .22, .30, .40, .55, .75]]
fig, ax = plt.subplots(6, 4, figsize=(11, 16))
for k, i in enumerate(picks):
    r, c = divmod(k, 2)
    ch = CX[bi[i]][:, ::-1] if bf[i] else CX[bi[i]]
    ax[r, 2 * c].imshow(X[i], cmap="gray"); ax[r, 2 * c].set_title(f"BRISC {meta.class_name[i]} ({meta.plane[i]})", fontsize=8)
    ax[r, 2 * c + 1].imshow(ch, cmap="gray"); ax[r, 2 * c + 1].set_title(f"best Cheng match, r = {bc[i]:.3f}" + (" (mirrored)" if bf[i] else ""), fontsize=8)
for axx in ax.ravel():
    axx.axis("off")
fig.tight_layout()
fig.savefig(OUT / "audit_pairs.png", dpi=110)
print("\nSaved:", OUT / "audit_pairs.png", "  <- open this and tell me where the pairs stop being the same image")
