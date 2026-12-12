#!/usr/bin/env python3
"""Transfer-learning authorized classifier using the genuine-key recovered magnitude.

Reads the existing NPZ dataset. Does not regenerate GS encryption or alter the
ciphertext-only attacker. Requires TensorFlow 2.x and an internet connection
the first time ImageNet weights are requested.
"""
import argparse, json, math, random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf


class MagnitudeSequence(tf.keras.utils.Sequence):
    def __init__(self, rows, root, batch_size=16, shuffle=False, seed=42):
        super().__init__()
        self.rows = rows.reset_index(drop=True)
        self.root = Path(root)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(self.rows))
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.order) / self.batch_size)

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)

    def __getitem__(self, i):
        ids = self.order[i*self.batch_size:(i+1)*self.batch_size]
        xs, ys = [], []
        for j in ids:
            row = self.rows.iloc[int(j)]
            with np.load(self.root / row["npz_path"], allow_pickle=False) as z:
                c = z["correct"].astype(np.float32)
                mag = np.sqrt(c[..., 0]**2 + c[..., 1]**2)
                mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
                rgb = np.repeat(mag[..., None], 3, axis=-1)
                rgb = tf.image.resize(rgb, (224, 224), antialias=True).numpy()
                # MobileNetV2 preprocess_input maps [0,255] to [-1,1].
                xs.append(rgb * 255.0)
                ys.append(int(z["label"]))
        return np.asarray(xs, np.float32), np.asarray(ys, np.int32)


def make_model(num_classes, imagenet=True):
    inp = tf.keras.Input((224, 224, 3), name="recovered_magnitude_rgb")
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.035),
        tf.keras.layers.RandomZoom(0.08),
        tf.keras.layers.RandomTranslation(0.04, 0.04),
    ], name="mild_face_augmentation")
    x = aug(inp)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    backbone = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet" if imagenet else None,
        input_shape=(224, 224, 3), pooling=None
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dense(512, activation="relu",
                              kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inp, out)
    return model, backbone


def callbacks(out, stage, patience):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            str(out / "authorized_best.keras"), monitor="val_accuracy",
            mode="max", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True,
            verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7,
            verbose=1),
        tf.keras.callbacks.CSVLogger(str(out / f"{stage}_log.csv")),
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("outputs/gs_dataset"))
    p.add_argument("--out", type=Path, default=Path("models/transfer_experiment"))
    p.add_argument("--epochs-head", type=int, default=15)
    p.add_argument("--epochs-finetune", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-imagenet", action="store_true",
                   help="Train MobileNetV2 from scratch if pretrained weights cannot be downloaded.")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    idx = pd.read_csv(args.data / "index.csv")
    train = idx[idx["split"] == "train"].copy()
    val = idx[(idx["split"] == "val") & (idx["view"] == "original")].copy()
    if train.empty or val.empty:
        raise ValueError("Missing train or validation rows.")
    labels = sorted(idx["label"].astype(int).unique())
    if labels != list(range(25)):
        raise ValueError(f"Expected labels 0..24, found {labels}")

    tr = MagnitudeSequence(train, args.data, args.batch_size, True, args.seed)
    va = MagnitudeSequence(val, args.data, args.batch_size, False, args.seed)
    model, backbone = make_model(25, imagenet=not args.no_imagenet)

    counts = train["label"].astype(int).value_counts().to_dict()
    total = len(train)
    class_weight = {int(k): total / (25.0 * int(v)) for k, v in counts.items()}

    print("TensorFlow:", tf.__version__)
    print("Visible GPUs:", tf.config.list_physical_devices("GPU"))
    print(f"Training rows: {len(train)}; validation originals: {len(val)}")
    print("Stage 1: train classifier head with frozen MobileNetV2")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(tr, validation_data=va, epochs=args.epochs_head,
                   callbacks=callbacks(args.out, "head", 6),
                   class_weight=class_weight, verbose=1)

    print("Stage 2: fine-tune the final MobileNetV2 layers")
    backbone.trainable = True
    # Fine-tune only the top 40 layers; keep batch-normalization layers frozen.
    for layer in backbone.layers[:-40]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(tr, validation_data=va, epochs=args.epochs_finetune,
                   callbacks=callbacks(args.out, "finetune", 8),
                   class_weight=class_weight, verbose=1)

    model.save(str(args.out / "authorized_final.keras"))
    with open(args.out / "training_summary.json", "w") as f:
        json.dump({
            "best_head_val_accuracy": float(max(h1.history["val_accuracy"])),
            "best_finetune_val_accuracy": float(max(h2.history["val_accuracy"])),
            "backbone": "MobileNetV2",
            "pretrained_imagenet": not args.no_imagenet,
            "input": "genuine-key recovered Fourier magnitude, resized 224x224 RGB",
        }, f, indent=2)
    print("Saved best/final authorized model to", args.out.resolve())


if __name__ == "__main__":
    main()
