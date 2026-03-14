import os
import json
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_JSON = os.path.join(BASE_DIR, "step1_processed/train_dataset.json")
TEST_JSON = os.path.join(BASE_DIR, "step1_processed/test_dataset.json")

OUTPUT_DIR = os.path.join(BASE_DIR, "step2_normalized")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def normalize_box(box, width, height):

    x0, y0, x1, y1 = box

    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0

    width = max(width, 1)
    height = max(height, 1)

    return [
        int(1000 * x0 / width),
        int(1000 * y0 / height),
        int(1000 * x1 / width),
        int(1000 * y1 / height),
    ]


def process_dataset(data):

    processed = []

    for sample in data:

        image_path = sample["image_path"]

        if not os.path.exists(image_path):
            print("missing image:", image_path)
            continue

        image = Image.open(image_path)
        width, height = image.size

        tokens = sample["tokens"]
        boxes = sample["bboxes"]
        labels = sample["label_ids"]

        if not (len(tokens) == len(boxes) == len(labels)):
            print("length mismatch:", sample["id"])
            continue

        normalized_boxes = [
            normalize_box(box, width, height)
            for box in boxes
        ]

        processed.append({
            "id": sample["id"],
            "image_path": image_path,
            "tokens": tokens,
            "bboxes": normalized_boxes,
            "labels": labels
        })

    return processed


def main():

    with open(TRAIN_JSON, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    with open(TEST_JSON, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    train_processed = process_dataset(train_data)
    test_processed = process_dataset(test_data)

    with open(os.path.join(OUTPUT_DIR, "train.json"), "w", encoding="utf-8") as f:
        json.dump(train_processed, f, indent=2, ensure_ascii=False)

    with open(os.path.join(OUTPUT_DIR, "test.json"), "w", encoding="utf-8") as f:
        json.dump(test_processed, f, indent=2, ensure_ascii=False)

    print("normalized dataset saved")


if __name__ == "__main__":
    main()