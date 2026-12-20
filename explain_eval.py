"""Step 6a: how well do the models' heatmaps land on the tumour?  Run AFTER run_all.sh has finished.

    python explain_eval.py                       # evaluates every finished run, then prints summary tables
    CUDA_VISIBLE_DEVICES=-1 python explain_eval.py   # same, on CPU (slower, but fine while training runs)

For each test slice it builds two heatmaps from the model's own prediction:
  cam_conv5     class activation map from the last conv layer (7x7, blurry)
  gradcam_conv4 Grad-CAM from an earlier layer (14x14, sharper)
and two trivial baselines that never look at the model:  centre (always look at the middle), random.
Metrics (all against the true tumour mask):
  pointing   1 if the hottest pixel lies inside the tumour (mask grown by 4 px)
  energy     share of total heat that falls inside the tumour
  dice_am    Dice between the hottest pixels (same count as tumour size) and the tumour
"""
import argparse, json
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
METHODS = ["cam_conv5", "gradcam_conv4", "centre", "random"]


def norm(t):
    mn = tf.reduce_min(t, axis=[1, 2, 3], keepdims=True)
    mx = tf.reduce_max(t, axis=[1, 2, 3], keepdims=True)
    return (t - mn) / (mx - mn + 1e-8)


def head(m):
    if any(l.name == "cls_lin" for l in m.layers):          # new variants: bias-free linear head
        W = m.get_layer("cls_lin").get_weights()[0]
        return W, np.zeros(W.shape[1], "float32")
    return m.get_layer("cls").get_weights()


def explain_batch(sub, W, b, x, gate=False):
    x = tf.convert_to_tensor(x)
    with tf.GradientTape() as tape:
        outs = sub(x, training=False)
        a4, a5 = outs[0], outs[1]
        if gate:   # gated model: features are averaged with the predicted tumour mask as weights
            w = tf.stop_gradient(tf.nn.avg_pool2d(outs[2], 32, 32, "VALID")) + 1e-3
            wmap = w / tf.reduce_sum(w, axis=[1, 2], keepdims=True)
        else:
            wmap = tf.ones_like(a5[..., :1]) / float(a5.shape[1] * a5.shape[2])
        logits = tf.matmul(tf.reduce_sum(a5 * wmap, axis=[1, 2]), W) + b
        pred = tf.argmax(logits, axis=1)
        score = tf.gather(logits, pred, batch_dims=1)
    g = tape.gradient(score, a4)
    gc = tf.nn.relu(tf.reduce_sum(a4 * tf.reduce_mean(g, axis=[1, 2], keepdims=True), -1, keepdims=True))
    cam = tf.nn.relu(tf.einsum("bhwc,bc->bhw", a5 * wmap, tf.gather(tf.transpose(W), pred)))[..., None]
    up = lambda t: norm(tf.image.resize(t, (C.IMG, C.IMG), method="bilinear"))[..., 0].numpy()
    return pred.numpy(), up(cam), up(gc)


def scores(H, mask):
    B = H.shape[0]
    flat = H.reshape(B, -1)
    ys, xs = np.divmod(flat.argmax(1), C.IMG)
    grown = tf.nn.max_pool2d(mask[..., None].astype("float32"), 2 * DIL + 1, 1, "SAME").numpy()[..., 0] > 0
    point = grown[np.arange(B), ys, xs].astype(float)
    energy = (H * mask).reshape(B, -1).sum(1) / (flat.sum(1) + 1e-8)
    dice = np.zeros(B)
    for i in range(B):
        k = int(mask[i].sum())
        top = np.zeros(flat.shape[1], bool)
        top[np.argpartition(-flat[i], k - 1)[:k]] = True
        dice[i] = 2 * (top & mask[i].ravel()).sum() / (2 * k)
    return point, energy, dice


def evaluate_run(run, meta, X, M, y):
    v, f = run.name.split("_f")[0], int(run.name.split("_f")[1].split("_")[0])
    kind = C.VARIANTS[v]["kind"]
    gate = kind == "mt_gate"
    te = C.role_idx(meta, f, "test")
    if a.limit:
        te = te[: a.limit]
    m = C.build_model(kind)
    m.load_weights(str(run / "best.weights.h5"))
    W, b = head(m)
    outs = [m.get_layer("conv4_block6_out").output, m.get_layer("conv5_block3_out").output]
    if gate:
        outs.append(m.get_layer("seg").output)
    sub = tf.keras.Model(m.input, outs)
    yy, xx = np.mgrid[:C.IMG, :C.IMG]
    centre = np.exp(-(((yy - 111.5) ** 2 + (xx - 111.5) ** 2) / (2 * (0.25 * C.IMG) ** 2))).astype("float32")
    rng = np.random.default_rng(f)
    rows = []
    for s in range(0, len(te), a.batch):
        idx = te[s:s + a.batch]
        x = tf.keras.applications.resnet50.preprocess_input(
            tf.image.grayscale_to_rgb(tf.cast(X[idx], tf.float32)[..., None]))
        pred, cam, gc = explain_batch(sub, W, b, x, gate)
        mask = M[idx] > 0
        rnd = norm(tf.image.resize(rng.random((len(idx), 14, 14, 1)).astype("float32"), (C.IMG, C.IMG))).numpy()[..., 0]
        maps = {"cam_conv5": cam, "gradcam_conv4": gc, "centre": np.broadcast_to(centre, cam.shape), "random": rnd}
        for name, H in maps.items():
            p, e, d = scores(np.asarray(H), mask)
            for j in range(len(idx)):
                rows.append({"variant": v, "fold": f, "method": name, "sample_id": meta.sample_id.iloc[idx[j]],
                             "y_true": int(y[idx[j]]), "y_pred": int(pred[j]),
                             "pointing": p[j], "energy": e[j], "dice_am": d[j]})
    pd.DataFrame(rows).to_csv(run / "explain_localization.csv", index=False)


def summarise():
    parts = [pd.read_csv(p) for p in sorted((C.ROOT / "runs").glob("*/explain_localization.csv"))]
    if not parts:
        print("No explain_localization.csv files yet."); return
    df = pd.concat(parts)
    base = df[df.method.isin(["centre", "random"])].drop_duplicates(["fold", "method", "sample_id"]).assign(variant="(no model)")
    df = pd.concat([df[~df.method.isin(["centre", "random"])], base])
    df["class"] = df.y_true.map(dict(enumerate(C.CLASS_NAMES)))
    cols = ["pointing", "energy", "dice_am"]

    def table(d, by):
        per_fold = d.groupby(by + ["fold"])[cols].mean().reset_index()
        g = per_fold.groupby(by)[cols]
        out = g.mean().round(3).astype(str) + " ± " + g.std().fillna(0).round(3).astype(str)
        out.insert(0, "folds", g.size())
        return out

    pd.set_option("display.width", 200)
    print("\n=== Heatmap localization, all tumour types (mean ± SD across folds; higher is better) ===")
    print(table(df, ["variant", "method"]).to_string())
    print("\n=== Pituitary only (small central tumours: the hard case) ===")
    print(table(df[df["class"] == "pituitary"], ["variant", "method"]).to_string())
    table(df, ["variant", "method"]).to_csv(C.ROOT / "runs" / "explain_summary.csv")
    print("\nPaired differences across folds (A minus B), pointing / energy / dice_am:")
    pf = df.groupby(["variant", "method", "fold"])[cols].mean()
    for meth in ["cam_conv5", "gradcam_conv4"]:
        for A, B in [("mt_aug", "cls_aug"), ("mt_noaug", "cls_noaug"), ("mt_gate", "mt_aug"),
                     ("mt_camloss", "mt_aug"), ("mt_gate", "cls_aug"), ("mt_camloss", "cls_aug")]:
            try:
                d = (pf.loc[(A, meth)] - pf.loc[(B, meth)]).dropna()
                print(f"  {meth:14s} {A} - {B}: " + "  ".join(f"{c} {d[c].mean():+.3f}" for c in cols) + f"   ({len(d)} folds)")
            except KeyError:
                pass


if not a.summary_only:
    C.setup_gpu(False)
    meta, X, M, y = C.load_data()
    for run in sorted((C.ROOT / "runs").glob("*")):
        if not (run / "metrics.json").exists() or (run / "explain_localization.csv").exists():
            continue
        print("Explaining", run.name, flush=True)
        evaluate_run(run, meta, X, M, y)
summarise()
