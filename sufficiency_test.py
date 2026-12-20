"""Step 6c: is the tumour SUFFICIENT?  (the opposite of the erase test)  Run after training, GPU or CPU.

    python sufficiency_test.py --batch 4

Four versions of every test slice are classified, and accuracy against the TRUE tumour type is recorded:
  full            the original slice
  tumour_only     everything except the tumour (grown 4 px) is blanked out
  tumour_erased   the tumour is blanked out (same as the erase test, but scored on accuracy)
  patch_only      only a same-shaped patch at another location is kept (control for "any small patch works")
Reading the table:  tumour_only high  -> the tumour alone is enough to name the tumour type.
                    tumour_erased high -> the model gets the answer from surrounding anatomy instead.
"""
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--limit", type=int, default=0, help="smoke test: N test slices per run")
ap.add_argument("--summary-only", action="store_true")
a = ap.parse_args()
DIL = 4
COLS = ["correct_full", "correct_tumour_only", "correct_tumour_erased", "correct_patch_only"]


def grow(mask):
    return tf.nn.max_pool2d(mask[..., None].astype("float32"), 2 * DIL + 1, 1, "SAME").numpy()[..., 0] > 0


def probs(m, imgs):
    x = tf.keras.applications.resnet50.preprocess_input(
        tf.image.grayscale_to_rgb(tf.cast(imgs, tf.float32)[..., None]))
    out = m(x, training=False)
    return (out[0] if isinstance(out, (list, tuple)) else out).numpy()


def shifted(mask, rng):
    out = np.zeros_like(mask)
    for i in range(len(mask)):
        for _ in range(40):
            dy, dx = rng.integers(40, 150, 2) * rng.choice([-1, 1], 2)
            cand = np.roll(mask[i], (int(dy), int(dx)), (0, 1))
            if not (cand & mask[i]).any():
                break
        out[i] = cand
    return out


def run_one(run, meta, X, M, y):
    v, f = run.name.split("_f")[0], int(run.name.split("_f")[1].split("_")[0])
    m = C.build_model(C.VARIANTS[v]["kind"])
    m.load_weights(str(run / "best.weights.h5"))
    te = C.role_idx(meta, f, "test")
    if a.limit:
        te = te[: a.limit]
    rng = np.random.default_rng(f)
    rows = []
    for s in range(0, len(te), a.batch):
        idx = te[s:s + a.batch]
        xb, mask = X[idx], M[idx] > 0
        fill = np.median(xb.reshape(len(idx), -1), axis=1)[:, None, None]
        gm = grow(mask)
        versions = [xb,
                    np.where(gm, xb, fill).astype(np.uint8),
                    np.where(gm, fill, xb).astype(np.uint8),
                    np.where(grow(shifted(mask, rng)), xb, fill).astype(np.uint8)]
        preds = [probs(m, im).argmax(1) for im in versions]
        for j in range(len(idx)):
            row = {"variant": v, "fold": f, "sample_id": meta.sample_id.iloc[idx[j]], "y_true": int(y[idx[j]])}
            row.update({c: float(p[j] == y[idx[j]]) for c, p in zip(COLS, preds)})
            rows.append(row)
    pd.DataFrame(rows).to_csv(run / "sufficiency_test.csv", index=False)


def summarise():
    parts = [pd.read_csv(p) for p in sorted((C.ROOT / "runs").glob("*/sufficiency_test.csv"))]
    if not parts:
        print("No sufficiency_test.csv files yet."); return
    df = pd.concat(parts)
    df["class"] = df.y_true.map(dict(enumerate(C.CLASS_NAMES)))

    def table(d):
        per_fold = d.groupby(["variant", "fold"])[COLS].mean().reset_index()
        g = per_fold.groupby("variant")[COLS]
        out = g.mean().round(3).astype(str) + " ± " + g.std().fillna(0).round(3).astype(str)
        out.insert(0, "folds", g.size())
        return out

    pd.set_option("display.width", 220)
    print("\n=== Accuracy when the model sees only part of the slice (all tumour types) ===")
    print(table(df).to_string())
    print("\n=== Pituitary only ===")
    print(table(df[df["class"] == "pituitary"]).to_string())
    table(df).to_csv(C.ROOT / "runs" / "sufficiency_summary.csv")


if not a.summary_only:
    C.setup_gpu(False)
    meta, X, M, y = C.load_data()
    for run in sorted((C.ROOT / "runs").glob("*")):
        if not (run / "metrics.json").exists() or (run / "sufficiency_test.csv").exists():
            continue
        print("Keep-only test:", run.name, flush=True)
        run_one(run, meta, X, M, y)
        tf.keras.backend.clear_session()
summarise()
