"""Final statistics for the paper: patient-level bootstrap confidence intervals and paired differences.

    python stats_report.py            (CPU only, about 1-2 minutes; run after all training and analysis tools are done)

Why patients, not slices: slices from one patient are not independent, so the bootstrap resamples whole PATIENTS
(5000 times). If a variant was trained with several seeds, predictions are averaged over seeds per slice first.
Paired differences use the SAME resampled patients for both variants, so they are fair comparisons.
Reading a difference row: 'diff [low, high]'. If the interval excludes 0, the difference is unlikely to be chance.
p_boot is the bootstrap two-sided p-value. With many comparisons, treat 0.01-0.05 as suggestive only.
Results are also saved as CSV files in  runs/stats/.
"""
import os, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("BT_ROOT", Path.home() / "brain_tumor_xai"))
RUNS = ROOT / "runs"
OUT = RUNS / "stats"
OUT.mkdir(parents=True, exist_ok=True)
CLASS_NAMES = ["meningioma", "glioma", "pituitary"]
REPS = 5000
ORDER = ["(centre guess)", "cls_noaug", "cls_aug", "mt_noaug", "mt_aug", "mt_gate", "mt_camloss"]
PAIRS = [("mt_aug", "cls_aug"), ("mt_noaug", "cls_noaug"), ("cls_aug", "cls_noaug"), ("mt_gate", "mt_aug"),
         ("mt_camloss", "mt_aug"), ("mt_gate", "cls_aug"), ("mt_camloss", "cls_aug"), ("mt_gate", "mt_camloss")]
LOC_PAIRS = PAIRS + [(v, "(centre guess)") for v in ["cls_aug", "mt_aug", "mt_gate", "mt_camloss"]]

meta = pd.read_csv(ROOT / "data" / "processed" / "splits.csv", dtype={"sample_id": str, "patient_id": str})
PID = dict(zip(meta.sample_id, meta.patient_id))
CLS = dict(zip(meta.sample_id, meta.class_name))
PCLS = meta.groupby("patient_id").class_name.first().to_dict()


def load(fname):
    parts = []
    for p in sorted(RUNS.glob(f"*/{fname}")):
        m = re.match(r"(.+)_f(\d+)_s(\d+)$", p.parent.name)
        if not m:
            continue
        d = pd.read_csv(p, dtype={"sample_id": str})
        d["variant"], d["fold"], d["seed"] = m.group(1), int(m.group(2)), int(m.group(3))
        parts.append(d)
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True)
    d["patient_id"] = d.sample_id.map(PID)
    d["class"] = d.sample_id.map(CLS)
    return d


def per_slice(d, cols):
    """One row per (variant, slice), averaged over seeds."""
    g = d.groupby(["variant", "sample_id", "patient_id", "class"], as_index=False)[cols].mean()
    return {v: t for v, t in g.groupby("variant")}


def fmt(p, lo, hi):
    return f"{p:.3f} [{lo:.3f}, {hi:.3f}]"


def analyse(tabs, cols, pairs, title, fname, show_pair_cols=None, seeds=None):
    tabs = {k: v for k, v in tabs.items() if v is not None and len(v)}
    tabs = {k: tabs[k] for k in ORDER if k in tabs} | {k: v for k, v in tabs.items() if k not in ORDER}
    if not tabs:
        print(f"\n[{title}] no data."); return
    pats = sorted(set.intersection(*[set(t.patient_id) for t in tabs.values()]))
    total = len(set.union(*[set(t.patient_id) for t in tabs.values()]))
    if not pats:
        print(f"\n[{title}] no patients in common."); return
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(pats), size=(REPS, len(pats)))
    pt, bs = {}, {}
    for name, t in tabs.items():
        t = t[t.patient_id.isin(pats)]
        g = t.groupby("patient_id")
        S = g[cols].sum().reindex(pats).fillna(0).to_numpy()
        n = g.size().reindex(pats).fillna(0).to_numpy()
        pt[name] = S.sum(0) / max(n.sum(), 1)
        bs[name] = S[idx].sum(1) / np.maximum(n[idx].sum(1), 1)[:, None]
    rows = []
    for name in tabs:
        r = {"variant": name}
        if seeds is not None:
            r["seeds"] = seeds.get(name, "-")
        for k, c in enumerate(cols):
            lo, hi = np.percentile(bs[name][:, k], [2.5, 97.5])
            r[c] = fmt(pt[name][k], lo, hi)
        rows.append(r)
    res = pd.DataFrame(rows).set_index("variant")
    prow = []
    for A, B in pairs:
        if A in bs and B in bs:
            dd = bs[A] - bs[B]
            r = {"comparison": f"{A} - {B}"}
            for k, c in enumerate(cols):
                if show_pair_cols and c not in show_pair_cols:
                    continue
                lo, hi = np.percentile(dd[:, k], [2.5, 97.5])
                p = min(1.0, 2 * min((dd[:, k] <= 0).mean(), (dd[:, k] >= 0).mean()))
                r[c] = f"{pt[A][k] - pt[B][k]:+.3f} [{lo:+.3f}, {hi:+.3f}] p={'<0.001' if p < 0.001 else f'{p:.3f}'}"
            prow.append(r)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(f"\n=== {title}  ({len(pats)} patients{'' if len(pats) == total else f' in common, of {total}'}; 95% CI) ===")
    print(res.to_string())
    res.to_csv(OUT / f"{fname}.csv")
    if prow:
        pr = pd.DataFrame(prow).set_index("comparison")
        print("\n  paired differences:")
        print(pr.to_string())
        pr.to_csv(OUT / f"{fname}_pairs.csv")


# ---------------- 1. accuracy ----------------
d = load("test_predictions.csv")
if d is not None:
    seeds = d.groupby("variant").seed.nunique().to_dict()
    d["correct"] = (d.y_true == d.y_pred).astype(float)
    analyse(per_slice(d, ["correct"]), ["correct"], PAIRS, "Slice-level test accuracy", "accuracy_slice", seeds=seeds)
    # patient level: average the slice probabilities of each patient, per seed, then average over seeds
    pc = [f"p_{n}" for n in CLASS_NAMES]
    g = d.groupby(["variant", "seed", "patient_id"])
    pm = g[pc].mean()
    pp = pm.reset_index()[["variant", "seed", "patient_id"]]
    pp["pcorrect"] = (pm.to_numpy().argmax(1) == g["y_true"].first().to_numpy()).astype(float)
    pp = pp.groupby(["variant", "patient_id"], as_index=False).pcorrect.mean()
    pp["class"] = pp.patient_id.map(PCLS)
    analyse({v: t for v, t in pp.groupby("variant")}, ["pcorrect"], PAIRS, "Patient-level test accuracy", "accuracy_patient", seeds=seeds)
    if "dice" in d:
        dd_ = d.dropna(subset=["dice"])
        analyse(per_slice(dd_, ["dice"]), ["dice"], [("mt_gate", "mt_aug"), ("mt_camloss", "mt_aug"), ("mt_aug", "mt_noaug")],
                "Segmentation Dice (multi-task variants)", "seg_dice")

# ---------------- 2. heatmap localization ----------------
d = load("explain_localization.csv")
if d is not None:
    cols = ["pointing", "energy", "dice_am"]
    base = d[d.method == "centre"].drop_duplicates(["sample_id"]).assign(variant="(centre guess)")
    for method in ["cam_conv5", "gradcam_conv4"]:
        dm = pd.concat([d[d.method == method], base])
        tabs = per_slice(dm, cols)
        analyse(tabs, cols, LOC_PAIRS, f"Heatmap localization, {method}, all tumours", f"loc_{method}")
        analyse({k: t[t["class"] == "pituitary"] for k, t in tabs.items()}, cols, LOC_PAIRS,
                f"Heatmap localization, {method}, PITUITARY only", f"loc_{method}_pituitary")

# ---------------- 3. erase-the-tumour test ----------------
d = load("deletion_test.csv")
if d is not None:
    d = d[d.correct.astype(str) == "True"].copy()
    d["flip_gap"] = d.flip_tumour - d.flip_control
    d["drop_gap"] = d.drop_tumour - d.drop_control
    cols = ["flip_tumour", "flip_control", "flip_gap", "drop_tumour", "drop_control", "drop_gap"]
    tabs = per_slice(d, cols)
    show = ["flip_gap", "drop_gap"]
    analyse(tabs, cols, PAIRS, "Erase-the-tumour test, correctly classified slices (gap = tumour - control)", "erase_test", show_pair_cols=show)
    analyse({k: t[t["class"] == "pituitary"] for k, t in tabs.items()}, cols, PAIRS,
            "Erase-the-tumour test, PITUITARY only", "erase_test_pituitary", show_pair_cols=show)

# ---------------- 4. keep-only-the-tumour test ----------------
d = load("sufficiency_test.csv")
if d is not None:
    cols = ["correct_full", "correct_tumour_only", "correct_tumour_erased", "correct_patch_only"]
    tabs = per_slice(d, cols)
    show = ["correct_tumour_only", "correct_tumour_erased"]
    analyse(tabs, cols, PAIRS, "Accuracy when only part of the slice is visible", "sufficiency", show_pair_cols=show)
    analyse({k: t[t["class"] == "pituitary"] for k, t in tabs.items()}, cols, PAIRS,
            "Accuracy when only part of the slice is visible, PITUITARY only", "sufficiency_pituitary", show_pair_cols=show)

print(f"\nTables saved in {OUT}")
