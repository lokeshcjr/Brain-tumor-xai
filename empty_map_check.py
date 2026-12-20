"""Diagnostic: how often is a heatmap EMPTY, and does it change the localization numbers?

    python empty_map_check.py --folds 0 1 --seed 42        (about 5 minutes; GPU or CPU)

A class-activation map keeps only positive evidence (ReLU). If the evidence for the predicted class is negative
at every location, the map is all zero and shows up blank. Such slices count as misses in explain_eval.py.
For each variant and tumour type this prints
  empty     share of slices whose map is completely blank
  pointing / energy under  relu  (what we reported)  and  shift  (same map, shifted so its minimum is 0: never blank)
"""
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1])
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--variants", nargs="+", default=["cls_aug", "mt_aug", "mt_camloss", "mt_gate"])
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
DIL = 4


def head(m):
    if any(l.name == "cls_lin" for l in m.layers):
        W = m.get_layer("cls_lin").get_weights()[0]
        return W, np.zeros(W.shape[1], "float32")
    return m.get_layer("cls").get_weights()


def norm(t):
    mn, mx = tf.reduce_min(t, axis=[1, 2, 3], keepdims=True), tf.reduce_max(t, axis=[1, 2, 3], keepdims=True)
    return (t - mn) / (mx - mn + 1e-8)


def scores(H, mask):
    B = H.shape[0]
    flat = H.reshape(B, -1)
    ys, xs = np.divmod(flat.argmax(1), C.IMG)
    grown = tf.nn.max_pool2d(mask[..., None].astype("float32"), 2 * DIL + 1, 1, "SAME").numpy()[..., 0] > 0
    point = grown[np.arange(B), ys, xs].astype(float)
    energy = (H * mask).reshape(B, -1).sum(1) / (flat.sum(1) + 1e-8)
    return point, energy


def evidence(m, kind, W, x):
    gate = kind == "mt_gate"
    outs = [m.get_layer("conv5_block3_out").output]
    if gate:
        outs.append(m.get_layer("seg").output)
    outs.append(m.get_layer("conv4_block6_out").output)          # keeps the output a list in every case
    o = tf.keras.Model(m.input, outs)(x, training=False)
    a5 = o[0]
    if gate:
        w = tf.nn.avg_pool2d(o[1], 32, 32, "VALID") + 1e-3
        wmap = w / tf.reduce_sum(w, axis=[1, 2], keepdims=True)
    else:
        wmap = tf.ones_like(a5[..., :1]) / float(a5.shape[1] * a5.shape[2])
    b = np.zeros(W.shape[1], "float32") if "cls_lin" in [l.name for l in m.layers] else head(m)[1]
    logits = tf.matmul(tf.reduce_sum(a5 * wmap, axis=[1, 2]), W) + b
    pred = tf.argmax(logits, axis=1)
    return tf.einsum("bhwc,bc->bhw", a5 * wmap, tf.gather(tf.transpose(W), pred)), pred


C.setup_gpu(False)
meta, X, M, y = C.load_data()
rows = []
for v in a.variants:
    kind = C.VARIANTS[v]["kind"]
    for f in a.folds:
        run = C.ROOT / "runs" / f"{v}_f{f}_s{a.seed}"
        if not (run / "best.weights.h5").exists():
            print("missing", run.name); continue
        print("checking", run.name, flush=True)
        m = C.build_model(kind)
        m.load_weights(str(run / "best.weights.h5"))
        W, _ = head(m)
        te = C.role_idx(meta, f, "test")
        if a.limit:
            te = te[: a.limit]
        for s in range(0, len(te), a.batch):
            idx = te[s:s + a.batch]
            x = tf.keras.applications.resnet50.preprocess_input(tf.image.grayscale_to_rgb(tf.cast(X[idx], tf.float32)[..., None]))
            e, pred = evidence(m, kind, W, x)
            e4 = e[..., None]
            relu_map = norm(tf.image.resize(tf.nn.relu(e4), (C.IMG, C.IMG)))[..., 0].numpy()
            shift_map = norm(tf.image.resize(e4, (C.IMG, C.IMG)))[..., 0].numpy()
            empty = (tf.reduce_max(tf.nn.relu(e), axis=[1, 2]).numpy() <= 0)
            mask = M[idx] > 0
            pr, er = scores(relu_map, mask)
            ps, es = scores(shift_map, mask)
            for j in range(len(idx)):
                rows.append({"variant": v, "class": C.CLASS_NAMES[int(y[idx[j]])], "empty": float(empty[j]),
                             "pointing_relu": pr[j], "pointing_shift": ps[j], "energy_relu": er[j], "energy_shift": es[j]})
        tf.keras.backend.clear_session()
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
cols = ["empty", "pointing_relu", "pointing_shift", "energy_relu", "energy_shift"]
print("\n=== All tumour types ===")
print(df.groupby("variant")[cols].mean().round(3).to_string())
print("\n=== By tumour type ===")
print(df.groupby(["variant", "class"])[cols].mean().round(3).to_string())
df.to_csv(C.ROOT / "runs" / "empty_map_check.csv", index=False)
