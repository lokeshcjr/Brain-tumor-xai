"""Summarise finished runs: mean +/- SD per variant, and paired differences across folds."""
import json
import pandas as pd
import common as C

rows = [json.load(open(p)) for p in sorted((C.ROOT / "runs").glob("*/metrics.json"))]
df = pd.DataFrame(rows)
cols = [c for c in ["test_acc", "test_macro_f1", "test_patient_acc", "test_seg_dice"] if c in df]
g = df.groupby("variant")[cols]
tab = g.mean().round(4).astype(str) + " ± " + g.std().fillna(0).round(4).astype(str)
tab.insert(0, "n_runs", g.size())
print(tab.to_string())
tab.to_csv(C.ROOT / "runs" / "ablation_summary.csv")

piv = df.groupby(["variant", "fold"]).test_acc.mean().unstack(0)
print("\nPaired differences in test accuracy across folds (A minus B):")
for A, B, what in [("mt_aug", "cls_aug", "segmentation effect, with augmentation"),
                   ("mt_noaug", "cls_noaug", "segmentation effect, no augmentation"),
                   ("cls_aug", "cls_noaug", "augmentation effect, classification only"),
                   ("mt_noaug", "cls_aug", "multi-task WITHOUT aug vs classifier WITH aug"),
                   ("mt_gate", "mt_aug", "NEW gated classifier vs plain multi-task"),
                   ("mt_camloss", "mt_aug", "NEW evidence-loss model vs plain multi-task"),
                   ("mt_gate", "cls_aug", "NEW gated classifier vs plain classifier")]:
    if A in piv and B in piv:
        d = (piv[A] - piv[B]).dropna()
        print(f"  {A} - {B}: mean {d.mean():+.4f}, wins {int((d > 0).sum())}/{len(d)} folds   [{what}]")
