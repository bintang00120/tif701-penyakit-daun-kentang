import argparse

import numpy as np
import tensorflow as tf

from data import CLASS_NAMES, load_image

MODEL_PATH = "cnn.keras"


def predict_image(image_path: str, model_path: str = MODEL_PATH) -> np.ndarray:
    """Muat model dan kembalikan probabilitas prediksi untuk satu gambar."""
    model = tf.keras.models.load_model(model_path)
    image = load_image(image_path)[None]
    return model.predict(image, verbose=0)[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prediksi penyakit daun kentang dari satu file gambar."
    )
    parser.add_argument("image_path", help="Path ke file gambar daun kentang.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    probabilities = predict_image(args.image_path)

    for class_name, prob in zip(CLASS_NAMES, probabilities):
        print(f"{class_name:13s} {prob:.2%}")

    predicted_label = CLASS_NAMES[int(probabilities.argmax())]
    print(f"Prediksi: {predicted_label}")


if __name__ == "__main__":
    main()

