import os
import json
import glob
import re
from collections import defaultdict

import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "SROIE2019")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

OUTPUT_DIR = os.path.join(BASE_DIR, "step1_processed")
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_LIST = [
    "O",
    "B-COMPANY", "I-COMPANY",
    "B-ADDRESS", "I-ADDRESS",
    "B-DATE", "I-DATE",
    "B-TOTAL", "I-TOTAL",
]

LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}

def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def safe_float(text):
    try:
        return float(text)
    except Exception:
        return None


def clean_total_text(text: str) -> str:
    """
    Chuẩn hóa text total để tăng match.
    """
    text = normalize_text(text)
    text = text.replace(",", "")
    text = text.replace(" ", "")
    return text


def tokenize_for_match(text: str):
    text = normalize_text(text)
    return text.split()

def parse_box_file(filepath):
    items = []

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split(",", 8)
            if len(parts) < 9:
                continue

            try:
                coords = list(map(int, parts[:8]))
            except ValueError:
                continue

            text = parts[8].strip()

            xs = coords[0::2]
            ys = coords[1::2]

            bbox = [min(xs), min(ys), max(xs), max(ys)]

            items.append({
                "text": text,
                "bbox": bbox,
            })

    return items


def parse_entities_file(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return json.load(f)

def mark_span_labels(labels, start_idx, span_len, field_name):
    if span_len <= 0:
        return

    labels[start_idx] = f"B-{field_name}"
    for i in range(1, span_len):
        labels[start_idx + i] = f"I-{field_name}"


def find_token_span(sequence_tokens, target_tokens):
    """
    Tìm target_tokens là subsequence trong sequence_tokens.
    Trả về start_idx hoặc -1.
    """
    if not sequence_tokens or not target_tokens:
        return -1

    n = len(sequence_tokens)
    m = len(target_tokens)

    if m > n:
        return -1

    for i in range(n - m + 1):
        if sequence_tokens[i:i + m] == target_tokens:
            return i
    return -1


def assign_bio_labels(box_items, entities):
    """
    Gán nhãn BIO theo box-level.
    Cải thiện so với cách cũ:
    - thử match theo chuỗi token liên tiếp
    - nếu không match span được thì fallback box-level contains
    """
    tokens = [normalize_text(item["text"]) for item in box_items]
    labels = ["O"] * len(tokens)

    fields = [
        ("COMPANY", entities.get("company", "")),
        ("ADDRESS", entities.get("address", "")),
        ("DATE", entities.get("date", "")),
        ("TOTAL", entities.get("total", "")),
    ]

    fields = sorted(fields, key=lambda x: len(normalize_text(str(x[1]))), reverse=True)

    occupied = [False] * len(tokens)

    for field_name, raw_value in fields:
        if raw_value is None:
            continue

        value = str(raw_value).strip()
        if not value:
            continue

        if field_name == "TOTAL":
            target_tokens = [clean_total_text(value)]
            seq_tokens = [clean_total_text(t) for t in tokens]
        else:
            target_tokens = tokenize_for_match(value)
            seq_tokens = tokens

        start = find_token_span(seq_tokens, target_tokens)
        if start != -1:
            span_len = len(target_tokens)
            if not any(occupied[start:start + span_len]):
                mark_span_labels(labels, start, span_len, field_name)
                for i in range(start, start + span_len):
                    occupied[i] = True

    for idx, token in enumerate(tokens):
        if labels[idx] != "O":
            continue

        for field_name, raw_value in fields:
            if raw_value is None:
                continue

            value = str(raw_value).strip()
            if not value:
                continue

            if field_name == "TOTAL":
                token_cmp = clean_total_text(token)
                value_cmp = clean_total_text(value)
            else:
                token_cmp = normalize_text(token)
                value_cmp = normalize_text(value)

            if token_cmp and value_cmp and (token_cmp in value_cmp or value_cmp in token_cmp):
                labels[idx] = f"B-{field_name}"
                break

    return labels

def process_split(split_dir, split_name):
    img_dir = os.path.join(split_dir, "img")
    box_dir = os.path.join(split_dir, "box")
    entities_dir = os.path.join(split_dir, "entities")

    img_files = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))

    print(f"\nProcessing {split_name}: {len(img_files)} images")

    dataset = []
    stats = defaultdict(int)

    for img_path in img_files:
        sample_id = os.path.splitext(os.path.basename(img_path))[0]
        box_path = os.path.join(box_dir, sample_id + ".txt")
        ent_path = os.path.join(entities_dir, sample_id + ".txt")

        if not os.path.exists(box_path):
            stats["missing_box"] += 1
            continue

        if not os.path.exists(ent_path):
            stats["missing_entity"] += 1
            continue

        img = cv2.imread(img_path)
        if img is None:
            stats["bad_image"] += 1
            continue

        h, w = img.shape[:2]

        box_items = parse_box_file(box_path)
        if not box_items:
            stats["empty_box_items"] += 1
            continue

        try:
            entities = parse_entities_file(ent_path)
        except Exception:
            stats["bad_entity_json"] += 1
            continue

        labels = assign_bio_labels(box_items, entities)

        tokens = [item["text"] for item in box_items]
        bboxes = [item["bbox"] for item in box_items]
        label_ids = [LABEL2ID[label] for label in labels]

        dataset.append({
            "id": sample_id,
            "image_path": img_path,
            "image_size": [w, h],
            "tokens": tokens,
            "bboxes": bboxes,        # pixel bbox
            "labels": labels,        # BIO text labels
            "label_ids": label_ids,  # integer labels
            "entities": entities,
        })

        stats["ok"] += 1

    print("Stats:", dict(stats))
    return dataset

def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved: {path} ({len(data)} samples)")


def save_label_config(path):
    config = {
        "label_list": LABEL_LIST,
        "label2id": LABEL2ID,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
        "num_labels": len(LABEL_LIST),
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"Saved: {path}")

def main():
    print("STEP 1: PREPARE SROIE 2019 DATASET")

    train_data = process_split(TRAIN_DIR, "train")
    test_data = process_split(TEST_DIR, "test")

    save_json(train_data, os.path.join(OUTPUT_DIR, "train_dataset.json"))
    save_json(test_data, os.path.join(OUTPUT_DIR, "test_dataset.json"))
    save_label_config(os.path.join(OUTPUT_DIR, "label_config.json"))

    print("\nDone step 1.")


if __name__ == "__main__":
    main()