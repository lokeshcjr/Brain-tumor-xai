"""Summarise external_audit.py's result: how much of BRISC is made of Cheng slices, and how?   python audit_summary.py"""
import os
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get("BT_ROOT", Path.home() / "brain_tumor_xai"))
a = pd.read_csv(ROOT / "data" / "external" / "brisc_processed" / "audit.csv", dtype={"best_cheng_sample": str})
c = pd.read_csv(ROOT / "data" / "processed" / "splits.csv", dtype={"sample_id": str, "patient_id": str})
T = 0.95
a["matched"] = a.best_corr >= T
m = a[a.matched].copy()
m["cheng_class"] = m.best_cheng_sample.map(dict(zip(c.sample_id, c.class_name)))
print(f"BRISC tumour images: {len(a)} | matched a Cheng slice (r >= {T}): {len(m)} ({len(m)/len(a):.1%}) | not matched: {len(a)-len(m)}")
print("\nMatched share by BRISC split and class:")
print(a.pivot_table(index="class_name", columns="split", values="matched", aggfunc=["mean", "sum"]).round(3).to_string())
print("\nDistinct Cheng slices that were matched:", m.best_cheng_sample.nunique(), "of", len(c),
      f"({m.best_cheng_sample.nunique()/len(c):.1%} of Cheng)")
per = m.groupby("best_cheng_sample").size()
print("BRISC images per matched Cheng slice:", per.value_counts().sort_index().to_dict(), "(1 = single copy, 2 = two copies, ...)")
print("Matched images that are MIRRORED copies:", int(m.mirrored.sum()), f"({m.mirrored.mean():.1%})")
print("\nDoes the BRISC label agree with the label of the matching Cheng slice?  (rows: BRISC, columns: Cheng)")
print(pd.crosstab(m.class_name, m.cheng_class).to_string())
print(f"label agreement: {(m.class_name == m.cheng_class).mean():.1%}")
print("\nNOT matched, by class and plane:")
print(pd.crosstab(a[~a.matched].class_name, a[~a.matched].plane).to_string())
print("\nBest correlation of the not-matched images:", a[~a.matched].best_corr.describe()[["min", "50%", "max"]].round(3).to_dict())

# --- do copies of the same Cheng slice sit on both sides of BRISC's own train/test split? ---
g = m.groupby("best_cheng_sample")
multi = g.size()[lambda x: x >= 2].index
both = (m[m.best_cheng_sample.isin(multi)].groupby("best_cheng_sample").split.nunique() == 2).sum()
print(f"\nCheng slices appearing 2+ times in BRISC: {len(multi)} | of these, with copies in BOTH BRISC train and BRISC test: {int(both)}")
train_slices = set(m[m.split == "train"].best_cheng_sample)
te = m[m.split == "test"]
n_leak = int(te.best_cheng_sample.isin(train_slices).sum())
print(f"Matched BRISC TEST images whose Cheng slice also appears in BRISC TRAIN: {n_leak} of {len(te)} ({n_leak / max(len(te), 1):.1%})")
