"""Train one run.  Example:  python train.py --variant mt_aug --fold 0 --seed 42 --batch 4 --mixed"""
import argparse, json, time
import numpy as np
import tensorflow as tf
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=list(C.VARIANTS))
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--mixed", action="store_true", help="mixed_float16 (saves VRAM)")
ap.add_argument("--epochs1", type=int, default=6)
ap.add_argument("--epochs2", type=int, default=20)
ap.add_argument("--lr1", type=float, default=1e-3)
ap.add_argument("--lr2", type=float, default=3e-5)
ap.add_argument("--patience", type=int, default=4)
ap.add_argument("--limit", type=int, default=0, help="smoke test: N slices per split")
a = ap.parse_args()

kind, augment = C.VARIANTS[a.variant]["kind"], C.VARIANTS[a.variant]["aug"]
multitask = kind != "cls"
run = C.ROOT / "runs" / f"{a.variant}_f{a.fold}_s{a.seed}"
if (run / "metrics.json").exists():
    print("Already done:", run); raise SystemExit
run.mkdir(parents=True, exist_ok=True)

C.setup_gpu(a.mixed)
tf.keras.utils.set_random_seed(a.seed)
meta, X, M, y = C.load_data()
tr, va, te = (C.role_idx(meta, a.fold, r) for r in ("train", "val", "test"))
if a.limit:
    rng = np.random.default_rng(0)
    tr, va, te = (rng.choice(i, min(a.limit, len(i)), replace=False) for i in (tr, va, te))
print(f"{a.variant} fold={a.fold} seed={a.seed}  train/val/test slices = {len(tr)}/{len(va)}/{len(te)}  mixed={a.mixed}")

train_ds = C.make_ds(X, M, y, tr, True, kind, a.batch, augment, a.seed)
val_ds = C.make_ds(X, M, y, va, False, kind, a.batch, False)
model = C.build_model(kind)
monitor = "val_cls_loss" if multitask else "val_loss"      # same quantity (classification loss) for all variants


def cb(tag):
    return [tf.keras.callbacks.EarlyStopping(monitor=monitor, mode="min", patience=a.patience, restore_best_weights=True),
            tf.keras.callbacks.CSVLogger(str(run / f"history_{tag}.csv"))]


t0 = time.time()
C.set_stage(model, 1); C.compile_model(model, kind, a.lr1)
model.fit(train_ds, validation_data=val_ds, epochs=a.epochs1, callbacks=cb("stage1"), verbose=2)
t1 = time.time()
C.set_stage(model, 2); C.compile_model(model, kind, a.lr2)
model.fit(train_ds, validation_data=val_ds, epochs=a.epochs2, callbacks=cb("stage2"), verbose=2)
t2 = time.time()
model.save_weights(str(run / "best.weights.h5"))

out = {"variant": a.variant, "fold": a.fold, "seed": a.seed, "batch": a.batch, "mixed": a.mixed,
       "n_train": len(tr), "n_val": len(va), "n_test": len(te),
       "sec_stage1": round(t1 - t0), "sec_stage2": round(t2 - t1)}
for name, idx in (("val", va), ("test", te)):
    res, df = C.evaluate(model, multitask, X, M, y, idx, meta, max(a.batch, 4))
    out.update({f"{name}_{k}": v for k, v in res.items()})
    df.to_csv(run / f"{name}_predictions.csv", index=False)
json.dump(out, open(run / "metrics.json", "w"), indent=2)
print(json.dumps(out, indent=2))
