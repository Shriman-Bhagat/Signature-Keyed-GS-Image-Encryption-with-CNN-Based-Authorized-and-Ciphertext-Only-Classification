#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path

def build_face_cnn(num_classes: int, input_shape=(256, 256, 2), learning_rate=1e-3):
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Install TensorFlow: pip install tensorflow") from exc
    inputs = tf.keras.Input(shape=input_shape, name="complex_frequency_input")
    x = inputs
    for filters in (32, 64, 128, 256):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="identity")(x)
    model = tf.keras.Model(inputs, outputs, name="face_identity_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def load_class_names(class_names_file="outputs/class_names.txt"):
    p = Path(class_names_file)
    if not p.exists():
        raise FileNotFoundError(p)
    names = [s.strip() for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(names) != 25:
        raise ValueError(f"Expected 25 classes, found {len(names)}")
    return names

def build_dual_models(class_names_file="outputs/class_names.txt"):
    names = load_class_names(class_names_file)
    return build_face_cnn(25), build_face_cnn(25), names

if __name__ == "__main__":
    a, b, names = build_dual_models()
    print(f"Created two matching CNNs with {len(names)} outputs.")
    print("Authorized parameters:", a.count_params())
    print("Attacker parameters:", b.count_params())
