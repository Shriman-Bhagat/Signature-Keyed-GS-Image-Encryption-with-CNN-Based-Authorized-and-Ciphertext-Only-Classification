#!/usr/bin/env python3
"""Train the authorized and ciphertext-only attacker CNNs.

Authorized CNN: receives the genuine-key processed complex spectrum (`correct`).
Attacker CNN: receives only the transmitted genuine-key ciphertext phase
              (`ciphertext_phase_u8`), encoded as cos(theta), sin(theta).
Both models use the same labelled source images and the same CNN architecture.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import tensorflow as tf
except ImportError as exc:
    raise SystemExit("TensorFlow missing. Install it in this environment first.") from exc

from cnn_models import build_face_cnn, load_class_names


class NPZSequence(tf.keras.utils.Sequence):
    """Read NPZ samples batch-by-batch to avoid loading the full dataset into RAM."""
    def __init__(self, rows, root, branch, batch_size=8, shuffle=False, seed=42):
        super().__init__()
        self.rows = rows.reset_index(drop=True)
        self.root = Path(root)
        self.branch = branch
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(self.rows))
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.indices) / self.batch_size)

    @staticmethod
    def ciphertext_to_channels(phase_u8):
        """Encode the transmitted quantized phase without applying the key."""
        theta = phase_u8.astype(np.float32) * (2.0 * np.pi / 255.0) - np.pi
        return np.stack((np.cos(theta), np.sin(theta)), axis=-1).astype(np.float32)

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __getitem__(self, batch_index):
        batch_ids = self.indices[
            batch_index * self.batch_size:(batch_index + 1) * self.batch_size
        ]
        xs, ys = [], []
        for idx in batch_ids:
            row = self.rows.iloc[int(idx)]
            sample_path = self.root / row["npz_path"]
            with np.load(sample_path, allow_pickle=False) as z:
                if self.branch == "authorized":
                    # Genuine-key output: use recovered Fourier magnitude.
                    # The diagnostic showed corr(magnitude, plaintext) ~= 0.9996.
                    complex_channels = z["correct"].astype(np.float32)
                    magnitude = np.sqrt(
                        np.square(complex_channels[..., 0]) +
                        np.square(complex_channels[..., 1])
                    )
                    # Per-image min-max normalization makes the grayscale
                    # representation numerically stable for the CNN.
                    magnitude = (magnitude - magnitude.min()) / (
                        magnitude.max() - magnitude.min() + 1e-8
                    )
                    x = magnitude[..., np.newaxis].astype(np.float32)
                elif self.branch == "attacker":
                    # Ciphertext only: do NOT call decrypt_to_complex_spectrum here.
                    x = self.ciphertext_to_channels(z["ciphertext_phase_u8"])
                else:
                    raise ValueError(f"Unknown branch: {self.branch}")
                y = int(z["label"])
            xs.append(x)
            ys.append(y)
        return np.stack(xs), np.asarray(ys, dtype=np.int32)


def json_safe_history(history):
    return {
        key: [float(v) for v in values]
        for key, values in history.items()
    }


def train_one_model(name, branch, train_rows, val_rows, args):
    print(f"\nTraining {name} ({branch} input)...")
    input_shape = (256, 256, 1) if branch == "authorized" else (256, 256, 2)
    model = build_face_cnn(
        25, input_shape=input_shape, learning_rate=args.learning_rate
    )
    train_seq = NPZSequence(
        train_rows, args.data, branch, args.batch_size, True, args.seed
    )
    val_seq = NPZSequence(
        val_rows, args.data, branch, args.batch_size, False, args.seed
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(args.out / f"{name}_best.keras"),
            monitor="val_accuracy", save_best_only=True, mode="max"
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=args.patience,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
        tf.keras.callbacks.CSVLogger(
            str(args.out / f"{name}_training_log.csv")
        ),
    ]

    history = model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(str(args.out / f"{name}_final.keras"))
    (args.out / f"{name}_history.json").write_text(
        json.dumps(json_safe_history(history.history), indent=2),
        encoding="utf-8",
    )

    best_val = max(history.history.get("val_accuracy", [0.0]))
    print(f"{name} best validation accuracy: {best_val:.4f}")

    del model, train_seq, val_seq, history
    tf.keras.backend.clear_session()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("outputs/gs_dataset"))
    parser.add_argument("--class-names", type=Path, default=Path("outputs/class_names.txt"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    index_file = args.data / "index.csv"
    if not index_file.exists():
        raise FileNotFoundError(index_file)
    index = pd.read_csv(index_file)
    class_names = load_class_names(args.class_names)

    labels = set(index["label"].astype(int).unique())
    if len(class_names) != 25 or labels != set(range(25)):
        raise ValueError("Expected 25 classes with labels 0..24.")

    # Training includes original + augmented training views.
    # Validation/test use original images only.
    train_rows = index[index["split"] == "train"].copy()
    val_rows = index[(index["split"] == "val") & (index["view"] == "original")].copy()
    test_rows = index[(index["split"] == "test") & (index["view"] == "original")].copy()

    if train_rows.empty or val_rows.empty or test_rows.empty:
        raise ValueError("Train, validation, or test split is empty.")

    # Fail early if the existing NPZ files do not contain the required fields.
    first_path = args.data / train_rows.iloc[0]["npz_path"]
    with np.load(first_path, allow_pickle=False) as z:
        required = {"correct", "ciphertext_phase_u8", "label"}
        missing = required.difference(z.files)
        if missing:
            raise ValueError(
                f"{first_path} is missing {sorted(missing)}. "
                "This dataset cannot be reused for the corrected experiment."
            )
        print("Stored correct-key representation shape:", z["correct"].shape)
        print("Authorized CNN input shape after magnitude conversion:", (256, 256, 1))
        print("Ciphertext phase shape:", z["ciphertext_phase_u8"].shape)

    print(f"TensorFlow: {tf.__version__}")
    print(f"Classes: {len(class_names)}")
    print(
        f"Samples — train views: {len(train_rows)}, "
        f"validation originals: {len(val_rows)}, "
        f"test originals: {len(test_rows)}"
    )
    print("Experiment: authorized uses genuine-key output; attacker uses ciphertext only.")

    # Retrain only the authorized branch. The existing attacker model is
    # unchanged and should be retained as the comparison baseline.
    train_one_model("authorized", "authorized", train_rows, val_rows, args)

    print("\nAuthorized magnitude model trained. Saved in:", args.out.resolve())
    print("Copy the existing attacker_best.keras into this output folder before evaluation.")


if __name__ == "__main__":
    main()
