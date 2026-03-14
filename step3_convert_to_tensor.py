import os
import json
from PIL import Image
from datasets import Dataset
from transformers import LayoutLMv3Processor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "step2_normalized")
OUTPUT_DIR = os.path.join(BASE_DIR, "step3_tensor_dataset")

BASE_MODEL = "microsoft/layoutlmv3-base"
MAX_LENGTH = 512

os.makedirs(OUTPUT_DIR, exist_ok=True)

processor = LayoutLMv3Processor.from_pretrained(
    BASE_MODEL,
    apply_ocr=False
)


def encode_example(example):

    image = Image.open(example["image_path"]).convert("RGB")

    encoding = processor(
        image,
        example["tokens"],
        boxes=example["bboxes"],
        word_labels=example["labels"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    # remove batch dimension
    encoding = {k: v.squeeze(0) for k, v in encoding.items()}

    return encoding


def main():

    with open(os.path.join(DATA_DIR, "train.json"), "r", encoding="utf-8") as f:
        train_data = json.load(f)

    with open(os.path.join(DATA_DIR, "test.json"), "r", encoding="utf-8") as f:
        test_data = json.load(f)

    train_dataset = Dataset.from_list(train_data)
    test_dataset = Dataset.from_list(test_data)

    train_dataset = train_dataset.map(
        encode_example,
        remove_columns=train_dataset.column_names
    )

    test_dataset = test_dataset.map(
        encode_example,
        remove_columns=test_dataset.column_names
    )

    train_dataset.save_to_disk(os.path.join(OUTPUT_DIR, "train"))
    test_dataset.save_to_disk(os.path.join(OUTPUT_DIR, "test"))

    print("Tensor dataset saved successfully!")


if __name__ == "__main__":
    main()