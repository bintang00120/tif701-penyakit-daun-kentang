import argparse
import json
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from data import CLASSES, IMAGE_SIZE, load, split

SEED = 42
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MNV2_WEIGHTS_PATH = "mnv2_imagenet.h5"


def build_model(model_name: str) -> models.Model:
    """Bangun arsitektur CNN kustom atau MobileNetV2 (transfer learning)."""
    input_shape = (*IMAGE_SIZE, 3)
    num_classes = len(CLASSES)

    augmentation = models.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )

    inputs = layers.Input(shape=input_shape)
    x = augmentation(inputs)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)

    if model_name == "cnn":
        for filters in (16, 32, 64, 128):
            x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = layers.MaxPooling2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(64, activation="relu")(x)
    else:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights=None,
        )
        base_model.load_weights(MNV2_WEIGHTS_PATH)
        base_model.trainable = False
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def compute_class_weights(y_train: np.ndarray, num_classes: int) -> dict[int, float]:
    """Hitung bobot kelas untuk menyeimbangkan distribusi data latih."""
    total = len(y_train)
    return {
        class_idx: float(total / (num_classes * (y_train == class_idx).sum()))
        for class_idx in range(num_classes)
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Latih model klasifikasi penyakit daun kentang."
    )
    parser.add_argument(
        "model",
        choices=("cnn", "mnv2"),
        help="Nama arsitektur model yang akan dilatih.",
    )
    parser.add_argument(
        "epochs",
        type=int,
        help="Jumlah epoch pelatihan.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(SEED)

    rows, _ = split()
    x_train, y_train, _ = load(rows, "train")
    x_val, y_val, _ = load(rows, "val")

    model = build_model(args.model)
    class_weights = compute_class_weights(y_train, len(CLASSES))

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            f"{args.model}.keras",
            save_best_only=True,
            monitor="val_loss",
        ),
        tf.keras.callbacks.CSVLogger(f"{args.model}_log.csv"),
    ]

    start_time = time.time()
    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        verbose=2,
        callbacks=callbacks,
    )
    elapsed_seconds = time.time() - start_time

    trainable_params = int(
        sum(np.prod(weight.shape) for weight in model.trainable_weights)
    )
    info = {
        "seconds": elapsed_seconds,
        "params": int(model.count_params()),
        "trainable": trainable_params,
        "weights": class_weights,
    }
    with open(f"{args.model}_info.json", "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2)


if __name__ == "__main__":
    main()

