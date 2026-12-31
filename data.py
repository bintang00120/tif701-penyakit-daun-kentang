import collections
import csv
import json
import os
import random

import numpy as np
from PIL import Image

ROOT = os.environ.get("DATA", "../pv/raw/color")
LEAFMAP_PATH = os.environ.get("LEAFMAP", "../pv/leaf-map.json")
IMAGE_SIZE = (128, 128)
CLASSES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]
CLASS_NAMES = ["Early blight", "Late blight", "Sehat"]
SPLIT_CSV = "split.csv"


def split(seed: int = 42) -> tuple[list[tuple[str, int, str, str]], int]:
    """Bagi dataset menjadi train/val/test (70/15/15) berdasarkan grup daun."""
    with open(LEAFMAP_PATH, encoding="utf-8") as file:
        leaf_map = json.load(file)

    rows: list[tuple[str, int, str, str]] = []
    rng = random.Random(seed)
    unmapped_count = 0

    for label, class_dir in enumerate(CLASSES):
        groups: dict[str, list[str]] = collections.defaultdict(list)
        class_path = os.path.join(ROOT, class_dir)

        for filename in sorted(os.listdir(class_path)):
            stem = os.path.splitext(filename.split("___")[-1])[0].lower().strip()
            matches = [
                value
                for value in leaf_map.get(stem, [])
                if value.startswith(f"{class_dir}:::")
            ]
            if not matches:
                unmapped_count += 1
            group_key = matches[0] if matches else filename
            groups[group_key].append(filename)

        group_keys = sorted(groups)
        rng.shuffle(group_keys)

        total_files = sum(len(items) for items in groups.values())
        assigned = 0

        for group_key in group_keys:
            if assigned < 0.70 * total_files:
                split_name = "train"
            elif assigned < 0.85 * total_files:
                split_name = "val"
            else:
                split_name = "test"

            for filename in groups[group_key]:
                rel_path = f"{class_dir}/{filename}"
                rows.append((rel_path, label, split_name, group_key))
                assigned += 1

    return rows, unmapped_count


def load_image(path: str) -> np.ndarray:
    """Baca satu gambar, konversi ke RGB, dan resize ke IMAGE_SIZE."""
    with Image.open(path) as img:
        resized = img.convert("RGB").resize(IMAGE_SIZE)
        return np.asarray(resized, dtype="float32")


def load(
    rows: list[tuple[str, int, str, str]],
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Muat seluruh gambar dan label untuk subset split tertentu."""
    selected = [row for row in rows if row[2] == split_name]
    images = np.stack(
        [load_image(os.path.join(ROOT, rel_path)) for rel_path, *_ in selected]
    ).astype("float32")
    labels = np.array([row[1] for row in selected])
    filenames = [row[0] for row in selected]
    return images, labels, filenames


def main() -> None:
    rows, unmapped_count = split()

    with open(SPLIT_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("file", "label", "split", "leaf_group"))
        writer.writerows(rows)

    counts = collections.Counter((row[2], row[1]) for row in rows)
    print(unmapped_count, counts)

    groups_by_split = {
        split_name: {row[3] for row in rows if row[2] == split_name}
        for split_name in ("train", "val", "test")
    }
    print(
        "overlap",
        len(groups_by_split["train"] & groups_by_split["val"]),
        len(groups_by_split["train"] & groups_by_split["test"]),
        len(groups_by_split["val"] & groups_by_split["test"]),
    )


if __name__ == "__main__":
    main()

