#!/usr/bin/env python3
"""Evaluate MobileNetV2 authorized model and existing ciphertext-only attacker."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support


def make_authorized(row, root):
    with np.load(root / row["npz_path"], allow_pickle=False) as z:
        c = z["correct"].astype(np.float32)
        m = np.sqrt(c[..., 0]**2 + c[..., 1]**2)
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)
        rgb = np.repeat(m[..., None], 3, axis=-1)
        rgb = tf.image.resize(rgb, (224, 224), antialias=True).numpy()
        return rgb * 255.0, int(z["label"])


def make_attacker(row, root):
    with np.load(root / row["npz_path"], allow_pickle=False) as z:
        u8 = z["ciphertext_phase_u8"]
        theta = u8.astype(np.float32) * (2*np.pi/255.0) - np.pi
        x = np.stack((np.cos(theta), np.sin(theta)), axis=-1).astype(np.float32)
        return x, int(z["label"])


def score(model, X, y, title):
    probs = model.predict(np.asarray(X), batch_size=16, verbose=1)
    pred = probs.argmax(axis=1)
    pr, rc, f1, _ = precision_recall_fscore_support(
        y, pred, labels=np.arange(25), average="macro", zero_division=0)
    result = {
        "test_samples": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_precision": float(pr), "macro_recall": float(rc), "macro_f1": float(f1),
    }
    print("\n" + title)
    for k, v in result.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("outputs/gs_dataset"))
    p.add_argument("--models", type=Path, default=Path("models/transfer_experiment"))
    p.add_argument("--attacker-models", type=Path, default=Path("models"))
    a = p.parse_args()
    rows = pd.read_csv(a.data / "index.csv")
    rows = rows[(rows.split == "test") & (rows.view == "original")].reset_index(drop=True)
    XA, XB, yA, yB = [], [], [], []
    for _, row in rows.iterrows():
        x, y = make_authorized(row, a.data); XA.append(x); yA.append(y)
        x, y = make_attacker(row, a.data); XB.append(x); yB.append(y)
    yA, yB = np.asarray(yA), np.asarray(yB)
    if not np.array_equal(yA, yB):
        raise RuntimeError("Test labels/order differ between branches.")
    am = tf.keras.models.load_model(str(a.models / "authorized_best.keras"))
    bm = tf.keras.models.load_model(str(a.attacker_models / "attacker_best.keras"))
    ar = score(am, XA, yA, "AUTHORIZED (genuine key)")
    br = score(bm, XB, yB, "ATTACKER (ciphertext only)")
    result = {"authorized": ar, "attacker": br,
              "accuracy_gap": ar["accuracy"] - br["accuracy"],
              "note": "Same original held-out test samples; attacker receives ciphertext phase only."}
    (a.models / "transfer_comparison.json").write_text(json.dumps(result, indent=2))
    print("\nSaved", a.models / "transfer_comparison.json")


if __name__ == "__main__":
    main()
