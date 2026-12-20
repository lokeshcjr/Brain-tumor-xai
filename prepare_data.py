"""Step 2: .mat files -> 224x224 arrays, quality checks, patient-level stratified 5-fold splits.

Run:  python prepare_data.py
Outputs (in ~/brain_tumor_xai/data/processed/):
  dataset_224.npz   X (N,224,224) uint8, M (N,224,224) uint8, y, sample_id, patient_id
  splits.csv        one row per slice, with role_f0..role_f4 in {train,val,test}
  qc_report.json    counts, duplicate and mask statistics
  qc_samples.png    sample slices with tumour outline: LOOK AT THIS to confirm orientation
"""
import hashlib, json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "brain_tumor_xai"
MAT = ROOT / "data" / "mat"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
IMG, SEED, N_FOLDS = 224, 42, 5
CLASS_NAMES = ["meningioma", "glioma", "pituitary"]          # Cheng labels 1, 2, 3 -> y = 0, 1, 2
EXPECTED = {"meningioma": 708, "glioma": 1426, "pituitary": 930}


def stem_key(p):
    try:
        return (0, int(p.stem))
    except ValueError:
        return (1, p.stem)


def load_one(path):
    with h5py.File(path, "r") as f:
        g = f["cjdata"]
        label = int(np.array(g["label"]).flatten()[0])
        pid = "".join(chr(int(c)) for c in np.array(g["PID"][()]).flatten())
        img = np.array(g["image"][()], dtype=np.float32).T      # MATLAB is column-major -> transpose
        msk = np.array(g["tumorMask"][()]).T
    return label, pid, img, msk


def to_224(img, msk):
    lo, hi = float(img.min()), float(img.max())
    u8 = np.rint((img - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)       # per-slice min-max
    im = np.asarray(Image.fromarray(u8).resize((IMG, IMG), Image.Resampling.BILINEAR))
    mm = Image.fromarray((msk > 0).astype(np.uint8) * 255).resize((IMG, IMG), Image.Resampling.BILINEAR)
    return im, (np.asarray(mm) > 127).astype(np.uint8)


files = sorted((p for p in MAT.rglob("*.mat") if p.name.lower() != "cvind.mat"), key=stem_key)
print(f"Reading {len(files)} slices ...")
X, M, rows, sizes = [], [], [], Counter()
for i, p in enumerate(files):
    label, pid, img, msk = load_one(p)
    sizes[img.shape] += 1
    im, mm = to_224(img, msk)
    X.append(im); M.append(mm)
    rows.append({"sample_id": p.stem, "patient_id": pid, "label": label, "orig_h": img.shape[0], "orig_w": img.shape[1]})
    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(files)}")
X, M = np.stack(X), np.stack(M)
meta = pd.DataFrame(rows)
meta["y"] = meta["label"] - 1
meta["class_name"] = meta["y"].map(dict(enumerate(CLASS_NAMES)))
meta["mask_area_frac"] = M.reshape(len(M), -1).mean(1)
meta["empty_mask"] = meta["mask_area_frac"] == 0
meta["dup_group"] = pd.factorize(pd.Series([hashlib.md5(x.tobytes()).hexdigest() for x in X]))[0]

# ---------------- quality checks ----------------
qc = {"n_slices": len(meta), "n_patients": int(meta.patient_id.nunique()),
      "original_sizes": {str(k): v for k, v in sizes.items()},
      "class_counts": meta.class_name.value_counts().to_dict()}
warn = []
if qc["class_counts"] != EXPECTED:
    warn.append(f"class counts {qc['class_counts']} differ from published {EXPECTED}: check label mapping")
multi = meta.groupby("patient_id").y.nunique()
qc["patients_with_multiple_classes"] = multi[multi > 1].index.tolist()
qc["empty_masks"] = int(meta.empty_mask.sum())
qc["mask_area_frac_by_class"] = meta.groupby("class_name").mask_area_frac.describe()[["mean", "50%", "min", "max"]].round(4).to_dict("index")
dsz = meta.groupby("dup_group").size()
dups = dsz[dsz > 1].index
qc["exact_duplicate_groups"] = int(len(dups))
qc["duplicate_groups_spanning_patients"] = int(sum(meta[meta.dup_group == g].patient_id.nunique() > 1 for g in dups))

# ---------------- patient-level stratified 5-fold splits ----------------
groups, y = meta.patient_id.to_numpy(), meta.y.to_numpy()
meta["fold"] = -1
outer = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
for k, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y, groups)):
    inner = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED + k)
    _, va_rel = next(inner.split(np.zeros(len(tr)), y[tr], groups[tr]))     # ~20% of train pool -> validation
    role = np.full(len(y), "train", dtype=object)
    role[tr[va_rel]] = "val"
    role[te] = "test"
    meta[f"role_f{k}"] = role
    meta.loc[te, "fold"] = k
    P = {r: set(groups[role == r]) for r in ("train", "val", "test")}
    assert not (P["train"] & P["val"]) and not (P["train"] & P["test"]) and not (P["val"] & P["test"]), \
        f"PATIENT LEAKAGE in fold {k}"
qc["split_audit"] = "no patient appears in more than one of train/val/test in any fold"
for k in range(N_FOLDS):
    t = meta[meta[f"role_f{k}"] == "test"]
    qc[f"fold{k}_test"] = {"patients": int(t.patient_id.nunique()), "slices": len(t), **t.class_name.value_counts().to_dict()}
qc["warnings"] = warn

np.savez_compressed(OUT / "dataset_224.npz", X=X, M=M, y=y.astype("int32"),
                    sample_id=meta.sample_id.to_numpy(), patient_id=meta.patient_id.to_numpy())
meta.to_csv(OUT / "splits.csv", index=False)
json.dump(qc, open(OUT / "qc_report.json", "w"), indent=2, default=str)

# ---------------- visual check ----------------
rng = np.random.default_rng(0)
fig, ax = plt.subplots(3, 4, figsize=(12, 9))
for r, c in enumerate(CLASS_NAMES):
    ids = rng.choice(np.where(meta.class_name == c)[0], 4, replace=False)
    for j, i in enumerate(ids):
        ax[r, j].imshow(X[i], cmap="gray")
        if M[i].any():
            ax[r, j].contour(M[i], levels=[0.5], colors="r", linewidths=1)
        ax[r, j].set_title(f"{c} | pt {meta.patient_id[i]}", fontsize=9)
        ax[r, j].axis("off")
plt.tight_layout(); plt.savefig(OUT / "qc_samples.png", dpi=100)

print(json.dumps(qc, indent=2, default=str))
print("\nSaved to", OUT)
for w in warn:
    print("WARNING:", w)
