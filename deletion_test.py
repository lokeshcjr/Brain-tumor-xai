"""Step 6b: does the prediction DEPEND on the tumour?  Run after training (and after explain_eval.py).

    python deletion_test.py --batch 4

For every test slice the model classified correctly, we
  (a) erase the tumour (true mask, grown 4 px, filled with the slice's median intensity), and
  (b) erase a same-shaped patch at another location that does not touch the tumour (control).
A model that really uses the tumour should change its answer / lose confidence far more in (a) than in (b).
Reported per variant (mean ± SD across folds):
  flip_tumour / flip_control   fraction of predictions that change
  drop_tumour / drop_control   average fall in probability of the original class
"""
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--limit", type=int, default=0, help="smoke test: N test slices per run")
ap.add_argument("--summary-only", action="store_true")
a = ap.parse_args()
DIL = 4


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
        x_del = np.where(grow(mask), fill, xb).astype(np.uint8)
        x_ctl = np.where(grow(shifted(mask, rng)), fill, xb).astype(np.uint8)
        p0, p1, p2 = probs(m, xb), probs(m, x_del), probs(m, x_ctl)
        pred = p0.argmax(1)
        ar = np.arange(len(idx))
        for j in range(len(idx)):
            rows.append({"variant": v, "fold": f, "sample_id": meta.sample_id.iloc[idx[j]], "y_true": int(y[idx[j]]),
                         "correct": bool(pred[j] == y[idx[j]]),
                         "flip_tumour": float(p1[j].argmax() != pred[j]), "flip_control": float(p2[j].argmax() != pred[j]),
                         "drop_tumour": float(p0[ar[j], pred[j]] - p1[ar[j], pred[j]]),
                         "drop_control": float(p0[ar[j], pred[j]] - p2[ar[j], pred[j]])})
    pd.DataFrame(rows).to_csv(run / "deletion_test.csv", index=False)


def summarise():
    parts = [pd.read_csv(p) for p in sorted((C.ROOT / "runs").glob("*/deletion_test.csv"))]
    if not parts:
        print("No deletion_test.csv files yet."); return
    df = pd.concat(parts)
    df = df[df.correct]
    df["class"] = df.y_true.map(dict(enumerate(C.CLASS_NAMES)))
    cols = ["flip_tumour", "flip_control", "drop_tumour", "drop_control"]

    def table(d):
        per_fold = d.groupby(["variant", "fold"])[cols].mean().reset_index()
        g = per_fold.groupby("variant")[cols]
        out = g.mean().round(3).astype(str) + " ± " + g.std().fillna(0).round(3).astype(str)
        out.insert(0, "folds", g.size())
        return out

    pd.set_option("display.width", 200)
    print("\n=== Erase-the-tumour test, correctly classified slices (a dependent model: tumour >> control) ===")
    print(table(df).to_string())
    print("\n=== Pituitary only ===")
    print(table(df[df["class"] == "pituitary"]).to_string())
    table(df).to_csv(C.ROOT / "runs" / "deletion_summary.csv")


if not a.summary_only:
    C.setup_gpu(False)
    meta, X, M, y = C.load_data()
    for run in sorted((C.ROOT / "runs").glob("*")):
        if not (run / "metrics.json").exists() or (run / "deletion_test.csv").exists():
            continue
        print("Erase test:", run.name, flush=True)
        run_one(run, meta, X, M, y)
        tf.keras.backend.clear_session()
summarise()
