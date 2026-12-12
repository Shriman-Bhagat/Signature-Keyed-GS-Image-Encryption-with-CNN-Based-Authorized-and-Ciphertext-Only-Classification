#!/usr/bin/env python3
"""Compare authorized and ciphertext-only attacker CNNs on identical test images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def ciphertext_to_channels(phase_u8):
    """Encode transmitted phase as cos/sin; no key is used."""
    theta = phase_u8.astype(np.float32) * (2.0 * np.pi / 255.0) - np.pi
    return np.stack((np.cos(theta), np.sin(theta)), axis=-1).astype(np.float32)


def collect_test_data(test_rows, data_root, branch):
    xs, ys, sample_ids = [], [], []
    for _, row in test_rows.iterrows():
        sample_path = data_root / row["npz_path"]
        with np.load(sample_path, allow_pickle=False) as z:
            if branch == "authorized":
                complex_channels = z["correct"].astype(np.float32)
                magnitude = np.sqrt(
                    np.square(complex_channels[..., 0]) +
                    np.square(complex_channels[..., 1])
                )
                magnitude = (magnitude - magnitude.min()) / (
                    magnitude.max() - magnitude.min() + 1e-8
                )
                x = magnitude[..., np.newaxis].astype(np.float32)
            elif branch == "attacker":
                x = ciphertext_to_channels(z["ciphertext_phase_u8"])
            else:
                raise ValueError(branch)
            xs.append(x)
            ys.append(int(z["label"]))
            sample_ids.append(str(row["source_sample_id"]))
    return np.stack(xs), np.asarray(ys, dtype=np.int32), sample_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("outputs/gs_dataset"))
    parser.add_argument("--class-names", type=Path, default=Path("outputs/class_names.txt"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    try:
        import tensorflow as tf
        import matplotlib.pyplot as plt
        from sklearn.metrics import (
            accuracy_score, balanced_accuracy_score,
            precision_recall_fscore_support, classification_report,
            confusion_matrix,
        )
    except ImportError as exc:
        raise SystemExit("Install TensorFlow, scikit-learn and matplotlib first.") from exc

    names = [
        s.strip() for s in args.class_names.read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    if len(names) != 25:
        raise ValueError(f"Expected 25 class names, got {len(names)}")

    index = pd.read_csv(args.data / "index.csv")
    test_rows = index[
        (index["split"] == "test") & (index["view"] == "original")
    ].copy().reset_index(drop=True)
    if test_rows.empty:
        raise ValueError("No original test images found.")

    # Both branches are evaluated on exactly these same source test images.
    args.models.mkdir(parents=True, exist_ok=True)

    def evaluate_one(model_name, branch):
        model_path = args.models / f"{model_name}_best.keras"
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        model = tf.keras.models.load_model(str(model_path))
        x, y, sample_ids = collect_test_data(test_rows, args.data, branch)
        probabilities = model.predict(x, batch_size=args.batch_size, verbose=1)
        predictions = probabilities.argmax(axis=1)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y, predictions, labels=np.arange(25), average="macro", zero_division=0
        )
        metrics = {
            "test_samples": int(len(y)),
            "accuracy": float(accuracy_score(y, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(f1),
            "mean_max_confidence": float(probabilities.max(axis=1).mean()),
            "mean_true_class_probability": float(
                probabilities[np.arange(len(y)), y].mean()
            ),
        }

        report = classification_report(
            y, predictions, labels=np.arange(25), target_names=names,
            output_dict=True, zero_division=0,
        )
        matrix = confusion_matrix(y, predictions, labels=np.arange(25))
        prefix = f"{model_name}_test"
        (args.models / f"{prefix}_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        (args.models / f"{prefix}_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        pd.DataFrame(matrix, index=names, columns=names).to_csv(
            args.models / f"{prefix}_confusion.csv"
        )
        pd.DataFrame({
            "sample_id": sample_ids,
            "true_label": y,
            "predicted_label": predictions,
            "true_identity": [names[i] for i in y],
            "predicted_identity": [names[i] for i in predictions],
            "max_confidence": probabilities.max(axis=1),
            "correct": predictions == y,
        }).to_csv(args.models / f"{prefix}_predictions.csv", index=False)

        plt.figure(figsize=(14, 12))
        plt.imshow(matrix, interpolation="nearest")
        plt.title(f"{model_name} — same held-out test images")
        plt.xlabel("Predicted identity")
        plt.ylabel("True identity")
        plt.xticks(range(25), names, rotation=90)
        plt.yticks(range(25), names)
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(args.models / f"{prefix}_confusion.png", dpi=160)
        plt.close()

        print(f"\n{model_name.upper()} RESULTS")
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
        del model
        return metrics

    authorized = evaluate_one("authorized", "authorized")
    attacker = evaluate_one("attacker", "attacker")

    comparison = {
        "authorized_key_available": authorized,
        "attacker_ciphertext_only": attacker,
        "accuracy_gap": authorized["accuracy"] - attacker["accuracy"],
        "test_protocol": (
            "Both models evaluated on the same original held-out test images. "
            "Authorized input is genuine-key processed; attacker input is the "
            "transmitted ciphertext phase encoded as cosine and sine channels."
        ),
        "security_note": (
            "This measures this specific supervised ciphertext-only attacker. "
            "It is not by itself a proof of cryptographic security."
        ),
    }
    (args.models / "final_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    print("\nSaved comparison to:", args.models / "final_comparison.json")


if __name__ == "__main__":
    main()
