import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from data import CLASS_NAMES, ROOT, load, split

MODEL_NAMES = ("cnn", "mnv2")
RESULTS_PATH = "results.json"
DPI = 200


def evaluate_model(
    model_name: str,
    x_test: np.ndarray,
    y_test: np.ndarray,
    files: list[str],
) -> tuple[dict, np.ndarray]:
    """Evaluasi satu model pada data uji dan kembalikan ringkasan serta confusion matrix."""
    model = tf.keras.models.load_model(f"{model_name}.keras")
    probs = model.predict(x_test, verbose=0)
    y_pred = probs.argmax(axis=1)

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        digits=4,
    )
    errors = [
        (
            files[idx],
            CLASS_NAMES[y_test[idx]],
            CLASS_NAMES[y_pred[idx]],
            float(probs[idx].max()),
        )
        for idx in np.where(y_test != y_pred)[0]
    ]

    result = {
        "report": report,
        "cm": cm.tolist(),
        "errors": errors,
    }
    return result, cm


def plot_confusion_matrix(cm: np.ndarray, output_path: str) -> None:
    """Simpan visualisasi confusion matrix ke file gambar."""
    num_classes = len(CLASS_NAMES)
    threshold = cm.max() / 2

    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.imshow(cm, cmap="Blues")

    for row in range(num_classes):
        for col in range(num_classes):
            value = cm[row, col]
            text_color = "white" if value > threshold else "black"
            ax.text(col, row, value, ha="center", va="center", color=text_color)

    ax.set_xticks(range(num_classes), CLASS_NAMES, fontsize=8)
    ax.set_yticks(range(num_classes), CLASS_NAMES, fontsize=8)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)


def plot_training_curves(log_path: str, output_path: str) -> None:
    """Simpan kurva loss dan akurasi dari log pelatihan CSV."""
    history = pd.read_csv(log_path)
    epochs = history["epoch"] + 1

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax, metric, title in zip(axes, ("loss", "accuracy"), ("Loss", "Akurasi")):
        ax.plot(epochs, history[metric], label="train")
        ax.plot(epochs, history[f"val_{metric}"], label="validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)


def save_image_grid(items: list[tuple[str, str]], output_path: str) -> None:
    """Simpan grid gambar berisi pasangan (path_relatif, judul)."""
    fig, axes = plt.subplots(1, len(items), figsize=(7, 2.4))
    for ax, (rel_path, title) in zip(np.atleast_1d(axes), items):
        ax.imshow(plt.imread(os.path.join(ROOT, rel_path)))
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)


def plot_preprocessing_example(
    rel_path: str,
    resized_image: np.ndarray,
    output_path: str,
) -> None:
    """Simpan contoh perbandingan gambar asli, resize, flip, dan rotasi."""
    raw_bytes = tf.io.read_file(os.path.join(ROOT, rel_path))
    original_image = tf.io.decode_jpeg(raw_bytes)
    resized_uint8 = resized_image.astype("uint8")

    panels = [
        (original_image, "Asli 256x256"),
        (resized_uint8, "Resize 128x128"),
        (np.fliplr(resized_uint8), "Contoh flip"),
        (np.rot90(resized_uint8), "Contoh rotasi"),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(7, 2.1))
    for ax, (image, title) in zip(axes, panels):
        ax.imshow(image)
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)


def main() -> None:
    rows, _ = split()
    x_test, y_test, files = load(rows, "test")

    results: dict[str, dict] = {}
    for model_name in MODEL_NAMES:
        result, cm = evaluate_model(model_name, x_test, y_test, files)
        results[model_name] = result
        plot_confusion_matrix(cm, f"cm_{model_name}.png")
        plot_training_curves(f"{model_name}_log.csv", f"curve_{model_name}.png")

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    samples = [
        (files[np.where(y_test == class_idx)[0][0]], CLASS_NAMES[class_idx])
        for class_idx in range(len(CLASS_NAMES))
    ]
    save_image_grid(samples, "samples.png")
    plot_preprocessing_example(files[0], x_test[0], "preprocess.png")

    mnv2_errors = results["mnv2"]["errors"][:4]
    if mnv2_errors:
        error_items = [
            (rel_path, f"{actual} -> {predicted} ({confidence:.2f})")
            for rel_path, actual, predicted, confidence in mnv2_errors
        ]
        save_image_grid(error_items, "errors.png")


if __name__ == "__main__":
    main()

