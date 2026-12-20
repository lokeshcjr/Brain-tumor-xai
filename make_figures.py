"""Paper figures.   python make_figures.py        (add --skip-examples to skip the heatmap-example figure)

Reads the tables written by stats_report.py (runs/stats/*.csv) and draws:
  fig0_methods        schematic of the two new methods
  fig1_accuracy       slice-level and patient-level accuracy with 95% CIs
  fig2_localization   heatmap localization (CAM)           fig2b_localization_gradcam  (same for Grad-CAM)
  fig3_erase_test     how often predictions flip when the tumour / a control patch is erased
  fig4_examples       example slices with every model's heatmap (needs the trained models; GPU or CPU)
Everything is saved to  <project>/figures/  as PNG (300 dpi) and PDF.
"""
import argparse, os, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ap = argparse.ArgumentParser()
ap.add_argument("--skip-examples", action="store_true")
ap.add_argument("--fold", type=int, default=0, help="fold whose models are used for fig4")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--per-class", type=int, default=2, help="example slices per tumour type in fig4")
a = ap.parse_args()

ROOT = Path(os.environ.get("BT_ROOT", Path.home() / "brain_tumor_xai"))
RUNS, STATS, FIG = ROOT / "runs", ROOT / "runs" / "stats", ROOT / "figures"
FIG.mkdir(exist_ok=True)
ORDER = ["cls_noaug", "cls_aug", "mt_noaug", "mt_aug", "mt_camloss", "mt_gate"]
NAMES = {"cls_noaug": "Classifier", "cls_aug": "Classifier\n+ aug", "mt_noaug": "Multi-task", "mt_aug": "Multi-task\n+ aug",
         "mt_camloss": "Evidence\nloss", "mt_gate": "Tumour-\ngated"}
COL = {"cls_noaug": "#B8B8B8", "cls_aug": "#8A8A8A", "mt_noaug": "#A9C9E3", "mt_aug": "#4F86B8",
       "mt_camloss": "#E69F00", "mt_gate": "#009E73"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "figure.dpi": 100})


def parse(s):
    m = re.match(r"\s*([-+]?\d*\.?\d+)\s*\[\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\]", str(s))
    return tuple(float(x) for x in m.groups())


def table(name):
    p = STATS / f"{name}.csv"
    return pd.read_csv(p, index_col=0) if p.exists() else None


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def dots(ax, df, col, title, ylim=None):
    for i, v in enumerate(ORDER):
        if v in df.index:
            p, lo, hi = parse(df.loc[v, col])
            ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], fmt="o", color=COL[v], ecolor="black", capsize=3, ms=7, lw=1)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([NAMES[v] for v in ORDER], fontsize=8)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=.3)


def bars(ax, df, col, title, ylabel=None, centre_label=True, nd=2):
    for i, v in enumerate(ORDER):
        if v in df.index:
            p, lo, hi = parse(df.loc[v, col])
            ax.bar(i, p, color=COL[v], width=.7)
            ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], color="black", capsize=2, lw=1)
            ax.text(i, hi + 0.01 * (ax.get_ylim()[1] or 1), f"{p:.{nd}f}", ha="center", va="bottom", fontsize=7)
    if "(centre guess)" in df.index:
        c = parse(df.loc["(centre guess)", col])[0]
        ax.axhline(c, ls="--", color="crimson", lw=1.1)
        if centre_label:
            ax.text(1.01, c, "centre\nguess", color="crimson", fontsize=7, va="center", ha="left", transform=ax.get_yaxis_transform())
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([NAMES[v] for v in ORDER], fontsize=8)
    ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)


def fig_accuracy():
    s, p = table("accuracy_slice"), table("accuracy_patient")
    if s is None or p is None:
        print("skip fig1: run stats_report.py first"); return
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    dots(ax[0], s, "correct", "Slice-level accuracy", (0.88, 0.99))
    dots(ax[1], p, "pcorrect", "Patient-level accuracy")
    ax[0].set_ylabel("Accuracy (95% CI)")
    fig.text(0.5, -0.02, "Patient-level bootstrap, 233 patients, 5-fold patient-wise cross-validation", ha="center", fontsize=8)
    fig.tight_layout()
    save(fig, "fig1_accuracy")


def fig_localization(method, name, label):
    a_, p_ = table(f"loc_{method}"), table(f"loc_{method}_pituitary")
    if a_ is None or p_ is None:
        print(f"skip {name}: run stats_report.py first"); return
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.2))
    for r, (col, lab) in enumerate([("pointing", "Pointing game (hottest pixel inside tumour)"),
                                    ("energy", "Share of heat inside tumour")]):
        for c, (df, who) in enumerate([(a_, "All tumours"), (p_, "Pituitary only")]):
            hi_all = max(parse(df.loc[v, col])[2] for v in df.index)
            ax[r, c].set_ylim(0, hi_all * 1.18)
            bars(ax[r, c], df, col, f"{who}", ylabel=lab if c == 0 else None, nd=2 if col == "pointing" else 3)
    fig.suptitle(f"Heatmap localization ({label}); bars show 95% CI over patients", y=1.0, fontsize=10)
    fig.tight_layout()
    save(fig, name)


def fig_erase():
    a_, p_ = table("erase_test"), table("erase_test_pituitary")
    if a_ is None or p_ is None:
        print("skip fig3: run stats_report.py first"); return
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for k, (df, who) in enumerate([(a_, "All tumours"), (p_, "Pituitary only")]):
        for i, v in enumerate(ORDER):
            if v not in df.index:
                continue
            for j, (col, colr) in enumerate([("flip_tumour", "#C0392B"), ("flip_control", "#7F8C8D")]):
                p, lo, hi = parse(df.loc[v, col])
                ax[k].bar(i + (j - .5) * .38, p, width=.36, color=colr, label=("Tumour erased" if col == "flip_tumour" else "Control patch erased") if i == 0 else None)
                ax[k].errorbar(i + (j - .5) * .38, p, yerr=[[p - lo], [hi - p]], color="black", capsize=2, lw=1)
        ax[k].set_xticks(range(len(ORDER)))
        ax[k].set_xticklabels([NAMES[v] for v in ORDER], fontsize=8)
        ax[k].set_title(who)
    ax[0].set_ylabel("Share of correct predictions that change")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "fig3_erase_test")


def box(ax, x, y, w, h, text, fc="#EEF3F8", ec="#34495E", fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p1, p2, text=None, color="#34495E", dy=0.12, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.2, linestyle=ls))
    if text:
        ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + dy, text, ha="center", fontsize=7, color=color)


def fig_methods():
    fig, ax = plt.subplots(2, 1, figsize=(11, 8.2))
    for axx in ax:
        axx.set_xlim(0, 12); axx.set_ylim(0, 4.2); axx.axis("off")
    # (a) gated
    t = ax[0]
    t.text(0, 4.0, "(a) Tumour-gated pooling", fontsize=11, fontweight="bold", va="top")
    box(t, 0.1, 1.9, 1.4, 0.9, "MRI slice")
    box(t, 2.2, 1.9, 1.8, 0.9, "ResNet50\nencoder")
    box(t, 4.8, 2.7, 1.9, 0.9, "Feature map\n7×7×2048", fc="#E8F6EF")
    box(t, 4.8, 0.6, 1.9, 0.9, "U-Net decoder", fc="#FEF5E7")
    box(t, 7.4, 0.6, 1.7, 0.9, "Predicted\ntumour mask", fc="#FEF5E7")
    box(t, 7.4, 1.9, 1.7, 0.7, "Weights w\n(mask pooled to 7×7)", fc="#FEF5E7", fs=7)
    box(t, 7.4, 2.9, 2.0, 0.8, "Weighted average\nΣ w·f / Σ w", fc="#E8F6EF")
    box(t, 10.0, 2.9, 1.8, 0.8, "Linear +\nsoftmax")
    box(t, 10.0, 1.4, 1.8, 0.8, "Tumour type", fc="#D5F5E3", ec="#1E8449")
    arrow(t, (1.5, 2.35), (2.2, 2.35)); arrow(t, (4.0, 2.55), (4.8, 3.05)); arrow(t, (4.0, 2.15), (4.8, 1.05))
    arrow(t, (6.7, 3.1), (7.4, 3.3)); arrow(t, (6.7, 1.05), (7.4, 1.05)); arrow(t, (8.25, 1.5), (8.25, 1.9))
    arrow(t, (8.25, 2.6), (8.25, 2.9), "stop-gradient", dy=-0.02, color="#B03A2E", ls="--")
    arrow(t, (9.4, 3.3), (10.0, 3.3)); arrow(t, (10.9, 2.9), (10.9, 2.2))
    t.text(8.25, 0.25, "loss: BCE + Dice vs. true mask", ha="center", fontsize=7, color="#B9770E")
    t.text(10.9, 1.1, "loss: cross-entropy", ha="center", fontsize=7, color="#1E8449")
    # (b) evidence loss
    b = ax[1]
    b.text(0, 4.0, "(b) Evidence loss", fontsize=11, fontweight="bold", va="top")
    box(b, 0.1, 1.9, 1.4, 0.9, "MRI slice")
    box(b, 2.2, 1.9, 1.8, 0.9, "ResNet50\nencoder")
    box(b, 4.8, 2.4, 1.9, 0.9, "Feature map\n7×7×2048", fc="#E8F6EF")
    box(b, 4.8, 0.5, 1.9, 0.9, "Decoder +\nmask loss (as in\nmulti-task)", fc="#FEF5E7", fs=7)
    box(b, 7.4, 3.2, 1.9, 0.7, "Global average\npool", fs=7)
    box(b, 7.4, 1.5, 1.9, 0.9, "Same linear layer\nat every location:\nevidence map 7×7", fc="#FDEDEC", fs=7)
    box(b, 9.9, 3.2, 1.9, 0.7, "Linear + softmax", fs=7)
    box(b, 9.9, 2.1, 1.9, 0.6, "Tumour type", fc="#D5F5E3", ec="#1E8449", fs=8)
    box(b, 9.9, 0.4, 1.9, 1.1, "Evidence loss:\nshare of positive\nevidence outside the\ntrue tumour", fc="#FDEDEC", ec="#B03A2E", fs=7)
    arrow(b, (1.5, 2.35), (2.2, 2.35)); arrow(b, (4.0, 2.6), (4.8, 2.85)); arrow(b, (4.0, 2.15), (4.8, 1.0))
    arrow(b, (6.7, 3.0), (7.4, 3.5)); arrow(b, (6.7, 2.6), (7.4, 2.1)); arrow(b, (9.3, 3.55), (9.9, 3.55)); arrow(b, (10.85, 3.2), (10.85, 2.7))
    arrow(b, (9.3, 1.95), (9.9, 1.2), color="#B03A2E"); b.text(8.2, 0.9, "uses the true mask in training only;\nno mask needed at test time", ha="center", fontsize=7, color="#B03A2E")
    fig.tight_layout()
    save(fig, "fig0_methods")


# ---------------- fig4: example heatmaps (needs the models) ----------------
def fig_examples():
    import tensorflow as tf
    import common as C

    def head(m):
        if any(l.name == "cls_lin" for l in m.layers):
            W = m.get_layer("cls_lin").get_weights()[0]
            return W, np.zeros(W.shape[1], "float32")
        return m.get_layer("cls").get_weights()

    def norm(t):
        mn, mx = tf.reduce_min(t, axis=[1, 2, 3], keepdims=True), tf.reduce_max(t, axis=[1, 2, 3], keepdims=True)
        return (t - mn) / (mx - mn + 1e-8)

    def cam_for(v, imgs):
        kind = C.VARIANTS[v]["kind"]
        run = RUNS / f"{v}_f{a.fold}_s{a.seed}"
        m = C.build_model(kind)
        m.load_weights(str(run / "best.weights.h5"))
        W, b = head(m)
        outs = [m.get_layer("conv4_block6_out").output, m.get_layer("conv5_block3_out").output]
        gate = kind == "mt_gate"
        if gate:
            outs.append(m.get_layer("seg").output)
        sub = tf.keras.Model(m.input, outs)
        x = tf.keras.applications.resnet50.preprocess_input(tf.image.grayscale_to_rgb(tf.cast(imgs, tf.float32)[..., None]))
        o = sub(x, training=False)
        a5 = o[1]
        if gate:
            w = tf.nn.avg_pool2d(o[2], 32, 32, "VALID") + 1e-3
            wmap = w / tf.reduce_sum(w, axis=[1, 2], keepdims=True)
        else:
            wmap = tf.ones_like(a5[..., :1]) / float(a5.shape[1] * a5.shape[2])
        logits = tf.matmul(tf.reduce_sum(a5 * wmap, axis=[1, 2]), W) + b
        pred = tf.argmax(logits, axis=1)
        cam = tf.nn.relu(tf.einsum("bhwc,bc->bhw", a5 * wmap, tf.gather(tf.transpose(W), pred)))[..., None]
        up = norm(tf.image.resize(cam, (C.IMG, C.IMG), method="bilinear"))[..., 0].numpy()
        tf.keras.backend.clear_session()
        return pred.numpy(), up

    ex_vars = ["cls_aug", "mt_aug", "mt_camloss", "mt_gate"]
    ex_vars = [v for v in ex_vars if (RUNS / f"{v}_f{a.fold}_s{a.seed}" / "best.weights.h5").exists()]
    if not ex_vars:
        print("skip fig4: no trained models found for that fold/seed"); return
    meta, X, M, y = C.load_data()
    te = C.role_idx(meta, a.fold, "test")
    ok = None
    for v in ex_vars:
        pr = pd.read_csv(RUNS / f"{v}_f{a.fold}_s{a.seed}" / "test_predictions.csv", dtype={"sample_id": str}).set_index("sample_id")
        good = set(pr.index[pr.y_pred == pr.y_true])
        ok = good if ok is None else ok & good
    rng = np.random.default_rng(0)
    chosen = []
    for c in range(3):
        ids = te[y[te] == c]
        area = M[ids].reshape(len(ids), -1).mean(1)
        by_size = ids[np.argsort(np.abs(area - np.median(area)))]       # closest to the typical tumour size first
        cand = [i for i in by_size if meta.sample_id.iloc[i] in ok][:15] or list(by_size[:15])
        chosen += list(rng.choice(cand, size=min(a.per_class, len(cand)), replace=False))
    imgs, masks = X[chosen], M[chosen] > 0
    maps = {v: cam_for(v, imgs)[1] for v in ex_vars}
    ncol = 1 + len(ex_vars)
    fig, axs = plt.subplots(len(chosen), ncol, figsize=(2.1 * ncol, 2.1 * len(chosen)))
    axs = np.atleast_2d(axs)
    for r, i in enumerate(chosen):
        panels = [("MRI + true outline", None)] + [(NAMES[v].replace("-\n", "-").replace("\n", " "), v) for v in ex_vars]
        for c, (title, v) in enumerate(panels):
            axx = axs[r, c]
            axx.imshow(imgs[r], cmap="gray")
            if v is not None:
                axx.imshow(maps[v][r], cmap="jet", alpha=0.45, vmin=0, vmax=1)
                if maps[v][r].max() <= 0:      # class-evidence map is empty: say so instead of leaving a blank panel
                    axx.text(0.5, 0.06, "no positive evidence", color="white", ha="center", va="bottom",
                             transform=axx.transAxes, fontsize=7, bbox=dict(fc="black", alpha=0.6, pad=1.5, lw=0))
            axx.contour(masks[r], levels=[0.5], colors="white", linewidths=1.0)
            axx.axis("off")
            if r == 0:
                axx.set_title(title, fontsize=8)
            if c == 0:
                axx.text(-0.04, 0.5, C.CLASS_NAMES[int(y[i])], rotation=90, ha="right", va="center", transform=axx.transAxes, fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig4_examples")


fig_methods()
fig_accuracy()
fig_localization("cam_conv5", "fig2_localization", "class activation map, last layer")
fig_localization("gradcam_conv4", "fig2b_localization_gradcam", "Grad-CAM, earlier layer")
fig_erase()
if not a.skip_examples:
    fig_examples()
print("Figures are in", FIG)
