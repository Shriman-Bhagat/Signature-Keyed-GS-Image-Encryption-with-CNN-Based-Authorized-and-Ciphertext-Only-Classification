#!/usr/bin/env python3
"""Regularized MobileNetV2 experiment for the authorized GS branch.

Uses the existing NPZ dataset and existing ImageNet MobileNetV2 weights.
Does not regenerate GS data and does not touch the attacker model.
Writes all outputs to a separate directory.
"""
import argparse
import json
import math
import random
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

    def __getitem__(self, batch_index):
        ids = self.order[batch_index * self.batch_size:(batch_index + 1) * self.batch_size]
        xs, ys = [], []
        for j in ids:
            row = self.rows.iloc[int(j)]
            with np.load(self.root / row['npz_path'], allow_pickle=False) as z:
                c = z['correct'].astype(np.float32)
                mag = np.sqrt(c[..., 0] ** 2 + c[..., 1] ** 2)
                mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
                rgb = np.repeat(mag[..., None], 3, axis=-1)
                rgb = tf.image.resize(rgb, (224, 224), antialias=True).numpy()
                xs.append(rgb * 255.0)
                ys.append(int(z['label']))
        return np.asarray(xs, np.float32), np.asarray(ys, np.int32)


def build_model(num_classes=25):
    inp = tf.keras.Input((224, 224, 3), name='recovered_magnitude_rgb')

    # Mild, identity-preserving augmentation. Avoid vertical flips and large rotations.
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.025),
        tf.keras.layers.RandomZoom(0.06),
        tf.keras.layers.RandomTranslation(0.025, 0.025),
        tf.keras.layers.RandomContrast(0.12),
    ], name='regularized_augmentation')

    x = aug(inp)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    backbone = tf.keras.applications.MobileNetV2(
        include_top=False, weights='imagenet', input_shape=(224, 224, 3), pooling=None
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dense(
        256, activation='relu',
        kernel_regularizer=tf.keras.regularizers.l2(5e-4),
        name='identity_features'
    )(x)
    x = tf.keras.layers.Dropout(0.50)(x)
    out = tf.keras.layers.Dense(num_classes, activation='softmax', name='identity_output')(x)
    return tf.keras.Model(inp, out), backbone


def make_callbacks(out_dir, stage, patience):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            str(out_dir / 'authorized_best.keras'), monitor='val_accuracy',
            mode='max', save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=patience, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.3, patience=3, min_lr=1e-7, verbose=1
        ),
        tf.keras.callbacks.CSVLogger(str(out_dir / f'{stage}_log.csv')),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('outputs/gs_dataset'))
    parser.add_argument('--out', type=Path, default=Path('models/regularized_experiment'))
    parser.add_argument('--epochs-head', type=int, default=20)
    parser.add_argument('--epochs-finetune', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    index = pd.read_csv(args.data / 'index.csv')
    train = index[index['split'] == 'train'].copy()
    val = index[(index['split'] == 'val') & (index['view'] == 'original')].copy()
    if train.empty or val.empty:
        raise ValueError('Train or validation split is empty.')
    found = sorted(index['label'].astype(int).unique().tolist())
    if found != list(range(25)):
        raise ValueError(f'Expected labels 0..24, found {found}')

    train_seq = MagnitudeSequence(train, args.data, args.batch_size, True, args.seed)
    val_seq = MagnitudeSequence(val, args.data, args.batch_size, False, args.seed)

    # Moderate inverse-frequency weighting; do not oversample the tiny validation set.
    counts = train['label'].astype(int).value_counts().to_dict()
    n = len(train)
    class_weight = {int(k): n / (25.0 * int(v)) for k, v in counts.items()}

    model, backbone = build_model(25)
    print('TensorFlow:', tf.__version__)
    print('Visible GPUs:', tf.config.list_physical_devices('GPU'))
    print(f'Train rows: {len(train)} | validation originals: {len(val)}')
    print('Stage 1: frozen MobileNetV2 feature extractor')
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    h1 = model.fit(
        train_seq, validation_data=val_seq, epochs=args.epochs_head,
        callbacks=make_callbacks(args.out, 'head', 7),
        class_weight=class_weight, verbose=1
    )

    print('Stage 2: conservative fine-tuning of final 30 backbone layers')
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    # Keep all BN statistics fixed for the small dataset.
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-6),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    h2 = model.fit(
        train_seq, validation_data=val_seq, epochs=args.epochs_finetune,
        callbacks=make_callbacks(args.out, 'finetune', 9),
        class_weight=class_weight, verbose=1
    )

    model.save(str(args.out / 'authorized_final.keras'))
    summary = {
        'backbone': 'MobileNetV2 ImageNet',
        'augmentation': ['horizontal_flip', 'rotation_0.025', 'zoom_0.06',
                         'translation_0.025', 'contrast_0.12'],
        'regularization': {'dropout': 0.50, 'dense_l2': 5e-4},
        'fine_tuned_backbone_layers': 30,
        'best_head_val_accuracy': float(max(h1.history['val_accuracy'])),
        'best_finetune_val_accuracy': float(max(h2.history['val_accuracy'])),
        'train_rows': int(len(train)),
        'validation_originals': int(len(val)),
        'note': 'Test set was not used for model selection.'
    }
    (args.out / 'training_summary.json').write_text(json.dumps(summary, indent=2))
    print('Saved model and logs to:', args.out.resolve())


if __name__ == '__main__':
    main()
