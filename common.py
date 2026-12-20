"""Shared code: data loading, models, losses, evaluation.  Project root: ~/brain_tumor_xai (or $BT_ROOT)."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import f1_score

IMG = 224
CLASS_NAMES = ["meningioma", "glioma", "pituitary"]
ROOT = Path(os.environ.get("BT_ROOT", Path.home() / "brain_tumor_xai"))
PROC = ROOT / "data" / "processed"
VARIANTS = {
    "cls_noaug": {"kind": "cls", "aug": False},          # classification only
    "cls_aug": {"kind": "cls", "aug": True},
    "mt_noaug": {"kind": "mt", "aug": False},            # + segmentation head
    "mt_aug": {"kind": "mt", "aug": True},
    "mt_gate": {"kind": "mt_gate", "aug": True},         # NEW: classifier pools features only inside predicted tumour
    "mt_camloss": {"kind": "mt_camloss", "aug": True},   # NEW: extra loss keeps class evidence on the tumour
}


def setup_gpu(mixed=False):
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    if mixed:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")


def load_data():
    meta = pd.read_csv(PROC / "splits.csv", dtype={"patient_id": str, "sample_id": str})
    z = np.load(PROC / "dataset_224.npz", allow_pickle=True)
    assert list(z["sample_id"].astype(str)) == list(meta.sample_id), "splits.csv and dataset_224.npz are out of sync"
    return meta, z["X"], z["M"], z["y"].astype("int32")


def role_idx(meta, fold, role):
    return np.where(meta[f"role_f{fold}"].to_numpy() == role)[0]


def make_ds(X, M, y, idx, training, kind, batch, augment, seed=0):
    multitask = kind != "cls"
    ds = tf.data.Dataset.from_tensor_slices((X[idx], M[idx], y[idx]))
    if training:
        ds = ds.shuffle(len(idx), seed=seed, reshuffle_each_iteration=True)

    def _prep(img, msk, lab):
        img = tf.cast(img, tf.float32)[..., None]
        msk = tf.cast(msk > 0, tf.float32)[..., None]
        if training and augment:
            flip = tf.random.uniform(()) > 0.5
            img = tf.cond(flip, lambda: tf.image.flip_left_right(img), lambda: img)
            msk = tf.cond(flip, lambda: tf.image.flip_left_right(msk), lambda: msk)
            img = tf.clip_by_value(img * tf.random.uniform((), 0.85, 1.15), 0.0, 255.0)
        img = tf.keras.applications.resnet50.preprocess_input(tf.image.grayscale_to_rgb(img))
        if not multitask:
            return img, lab
        tgt = {"cls": lab, "seg": msk}
        if kind == "mt_camloss":       # 7x7 tumour map (scaled to max 1) + one-hot label, packed for the evidence loss
            m7 = tf.nn.avg_pool2d(msk[None], 32, 32, "VALID")[0]
            m7 = m7 / (tf.reduce_max(m7) + 1e-6)
            onehot = tf.broadcast_to(tf.one_hot(lab, 3), (7, 7, 3))
            tgt["evid"] = tf.concat([onehot, m7], axis=-1)
        return img, tgt

    return ds.map(_prep, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def _conv_block(x, f, p):
    for j in range(2):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"{p}_c{j}")(x)
        x = layers.BatchNormalization(name=f"{p}_bn{j}")(x)
        x = layers.Activation("relu", name=f"{p}_a{j}")(x)
    return x


def build_model(kind):
    if kind in ("cls", "mt"):
        return _build_classic(kind == "mt")
    return _build_new(kind)


class MaskedPool(layers.Layer):
    """Average the 7x7 feature map using the (detached) predicted tumour mask as weights."""
    def call(self, inputs):
        feats, seg = inputs
        w = tf.stop_gradient(tf.nn.avg_pool2d(tf.cast(seg, tf.float32), 32, 32, "VALID")) + 1e-3
        return tf.reduce_sum(tf.cast(feats, tf.float32) * w, axis=[1, 2]) / tf.reduce_sum(w, axis=[1, 2])

    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], input_shape[0][-1])


def _build_new(kind):
    inp = layers.Input((IMG, IMG, 3), name="mri_input")
    weights = None if os.environ.get("BT_NO_PRETRAINED") else "imagenet"
    interp = os.environ.get("BT_UPSAMPLE", "bilinear")
    bb = tf.keras.applications.ResNet50(include_top=False, weights=weights, input_tensor=inp)
    bott = bb.get_layer("conv5_block3_out").output
    skips = [bb.get_layer(n).output for n in
             ["conv1_relu", "conv2_block3_out", "conv3_block4_out", "conv4_block6_out"]]
    d = bott
    for k, (skip, f) in enumerate(zip(reversed(skips), [256, 128, 64, 32])):
        d = layers.UpSampling2D(2, interpolation=interp, name=f"dec_up{k}")(d)
        d = layers.Concatenate(name=f"dec_cat{k}")([d, skip])
        d = _conv_block(d, f, f"dec_b{k}")
    d = layers.UpSampling2D(2, interpolation=interp, name="dec_up4")(d)
    d = _conv_block(d, 16, "dec_b4")
    seg = layers.Conv2D(1, 1, activation="sigmoid", dtype="float32", name="seg")(d)
    if kind == "mt_gate":
        pooled = MaskedPool(name="mpool", dtype="float32")([bott, seg])
    else:
        pooled = layers.GlobalAveragePooling2D(name="gap")(bott)
    pooled = layers.Dropout(0.3, name="drop")(pooled)
    lin = layers.Dense(3, use_bias=False, dtype="float32", name="cls_lin")       # same weights give per-location evidence
    cls = layers.Softmax(dtype="float32", name="cls")(lin(pooled))
    outs = [cls, seg]
    if kind == "mt_camloss":
        outs.append(layers.Activation("linear", dtype="float32", name="evid")(lin(bott)))
    return models.Model(inp, outs, name=f"resnet50_unet_{kind}")


def _build_classic(multitask):
    interp = os.environ.get("BT_UPSAMPLE", "bilinear")      # plan B if bilinear fails on GPU: export BT_UPSAMPLE=nearest
    inp = layers.Input((IMG, IMG, 3), name="mri_input")
    weights = None if os.environ.get("BT_NO_PRETRAINED") else "imagenet"
    bb = tf.keras.applications.ResNet50(include_top=False, weights=weights, input_tensor=inp)
    bott = bb.get_layer("conv5_block3_out").output
    c = layers.GlobalAveragePooling2D(name="gap")(bott)
    c = layers.Dropout(0.3, name="drop")(c)
    cls = layers.Dense(3, activation="softmax", dtype="float32", name="cls")(c)
    if not multitask:
        return models.Model(inp, cls, name="resnet50_cls")
    skips = [bb.get_layer(n).output for n in
             ["conv1_relu", "conv2_block3_out", "conv3_block4_out", "conv4_block6_out"]]
    d = bott
    for k, (skip, f) in enumerate(zip(reversed(skips), [256, 128, 64, 32])):
        d = layers.UpSampling2D(2, interpolation=interp, name=f"dec_up{k}")(d)
        d = layers.Concatenate(name=f"dec_cat{k}")([d, skip])
        d = _conv_block(d, f, f"dec_b{k}")
    d = layers.UpSampling2D(2, interpolation=interp, name="dec_up4")(d)
    d = _conv_block(d, 16, "dec_b4")
    seg = layers.Conv2D(1, 1, activation="sigmoid", dtype="float32", name="seg")(d)
    return models.Model(inp, [cls, seg], name="resnet50_unet_multitask")


def dice_coef(y_true, y_pred, smooth=1.0):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true = tf.reshape(y_true, [tf.shape(y_true)[0], -1])
    y_pred = tf.reshape(y_pred, [tf.shape(y_pred)[0], -1])
    inter = tf.reduce_sum(y_true * y_pred, axis=1)
    return tf.reduce_mean((2 * inter + smooth) / (tf.reduce_sum(y_true, 1) + tf.reduce_sum(y_pred, 1) + smooth))


def bce_dice_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    return bce + (1.0 - dice_coef(y_true, y_pred))


def evid_loss(y_true, y_pred, floor=1e-4):
    """Share of the true class's positive evidence (7x7) that lies away from the tumour. 0 = all on the tumour."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    e = tf.reduce_sum(y_pred * y_true[..., :3], axis=-1)
    p = tf.nn.relu(e) + floor
    p = p / tf.reduce_sum(p, axis=[1, 2], keepdims=True)
    return tf.reduce_mean(tf.reduce_sum(p * (1.0 - y_true[..., 3]), axis=[1, 2]))


HEAD_PREFIX = ("dec_", "gap", "drop", "cls", "seg", "mri_input", "evid", "mpool")


def set_stage(m, stage):
    """stage 1: encoder frozen.  stage 2: encoder trainable except BatchNorm (kept frozen)."""
    for l in m.layers:
        if l.name.startswith(HEAD_PREFIX):
            continue
        l.trainable = (stage == 2) and not isinstance(l, layers.BatchNormalization)


def compile_model(m, kind, lr, evid_weight=0.5):
    opt = tf.keras.optimizers.Adam(lr)
    # XLA off: its mixed-precision check rejects the bilinear-upsampling gradient on GPU
    if kind == "mt_camloss":
        m.compile(opt, jit_compile=False,
                  loss={"cls": "sparse_categorical_crossentropy", "seg": bce_dice_loss, "evid": evid_loss},
                  loss_weights={"cls": 1.0, "seg": 1.0, "evid": evid_weight},
                  metrics={"cls": ["accuracy"], "seg": [dice_coef]})
    elif kind != "cls":
        m.compile(opt, jit_compile=False, loss={"cls": "sparse_categorical_crossentropy", "seg": bce_dice_loss},
                  loss_weights={"cls": 1.0, "seg": 1.0},
                  metrics={"cls": ["accuracy"], "seg": [dice_coef]})
    else:
        m.compile(opt, jit_compile=False, loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def evaluate(m, multitask, X, M, y, idx, meta, batch, seg_thr=0.5):
    out = m.predict(make_ds(X, M, y, idx, False, "mt" if multitask else "cls", batch, False), verbose=0)
    P, S = (out[0], out[1]) if multitask else (out, None)
    yt, pred = y[idx], P.argmax(1)
    df = pd.DataFrame({"sample_id": meta.sample_id.to_numpy()[idx],
                       "patient_id": meta.patient_id.to_numpy()[idx], "y_true": yt, "y_pred": pred})
    for k, n in enumerate(CLASS_NAMES):
        df[f"p_{n}"] = P[:, k]
    res = {"acc": float((pred == yt).mean()), "macro_f1": float(f1_score(yt, pred, average="macro"))}
    pp = df.groupby("patient_id").agg(y=("y_true", "first"),
                                      **{f"p{k}": (f"p_{n}", "mean") for k, n in enumerate(CLASS_NAMES)})
    res["patient_acc"] = float((pp[["p0", "p1", "p2"]].to_numpy().argmax(1) == pp["y"].to_numpy()).mean())
    if multitask:
        gt, pr = M[idx] > 0, S[..., 0] > seg_thr
        inter = (gt & pr).sum((1, 2))
        df["dice"] = 2 * inter / (gt.sum((1, 2)) + pr.sum((1, 2)) + 1e-8)
        res["seg_dice"] = float(df["dice"].mean())
    return res, df
