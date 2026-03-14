import os
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from datasets import Dataset, load_from_disk
from transformers import (
    LayoutLMv3Processor,
    LayoutLMv3ForTokenClassification,
    Trainer,
    default_data_collator,
)
from seqeval.metrics import precision_score, recall_score, f1_score
import csv


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset đã convert tensor
TEST_DATASET = os.path.join(BASE_DIR, "step3_tensor_dataset", "test")

# label config
LABEL_JSON = os.path.join(BASE_DIR, "step1_processed", "label_config.json")

# model đã train
MODEL_DIR = os.path.join(BASE_DIR, "models", "layoutlmv3_finetuned")


# =========================
# Load label config
# =========================
with open(LABEL_JSON, "r", encoding="utf-8") as f:
    label_config = json.load(f)

id2label = {int(k): v for k, v in label_config["id2label"].items()}


# =========================
# Load dataset tensor
# =========================
test_dataset = load_from_disk(TEST_DATASET)
test_dataset.set_format("torch")


# =========================
# Load model
# =========================
processor = LayoutLMv3Processor.from_pretrained(MODEL_DIR)
model = LayoutLMv3ForTokenClassification.from_pretrained(MODEL_DIR)


# =========================
# Trainer
# =========================
trainer = Trainer(
    model=model,
    data_collator=default_data_collator,
)


# =========================
# Predict
# =========================
pred_output = trainer.predict(test_dataset)

predictions = np.argmax(pred_output.predictions, axis=2)
labels = pred_output.label_ids


true_predictions = []
true_labels = []

for pred, lab in zip(predictions, labels):

    pred_seq = []
    label_seq = []

    for p, l in zip(pred, lab):

        if l == -100:
            continue

        pred_seq.append(id2label[int(p)])
        label_seq.append(id2label[int(l)])

    true_predictions.append(pred_seq)
    true_labels.append(label_seq)


# =========================
# Metrics
# =========================
precision = precision_score(true_labels, true_predictions)
recall = recall_score(true_labels, true_predictions)
f1 = f1_score(true_labels, true_predictions)

flat_preds = sum(true_predictions, [])
flat_labels = sum(true_labels, [])

accuracy = sum(p == l for p, l in zip(flat_preds, flat_labels)) / len(flat_labels)


print("\nEvaluation results")
print("-------------------")
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
print("Accuracy:", accuracy)


# =========================
# Save prediction match file
# =========================

match_path = os.path.join(MODEL_DIR, "token_predictions.csv")

with open(match_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "sample_id",
        "token_index",
        "true_label",
        "pred_label",
        "match"
    ])

    for sample_id, (pred_seq, label_seq) in enumerate(zip(true_predictions, true_labels)):

        for token_idx, (pred, label) in enumerate(zip(pred_seq, label_seq)):

            match = pred == label

            writer.writerow([
                sample_id,
                token_idx,
                label,
                pred,
                match
            ])

print("Prediction match file saved:", match_path)

# =========================
# Plot chart
# =========================
metrics = ["Precision", "Recall", "F1", "Accuracy"]
values = [precision, recall, f1, accuracy]

plt.figure(figsize=(8,5))

plt.bar(metrics, values)

plt.ylim(0,1)

plt.title("LayoutLMv3 Token Evaluation")
plt.ylabel("Score")

for i,v in enumerate(values):
    plt.text(i, v+0.02, f"{v:.3f}", ha="center")

plt.tight_layout()

chart_path = os.path.join(MODEL_DIR, "token_eval_chart.png")

plt.savefig(chart_path)

plt.show()

print("Chart saved:", chart_path)


# =========================
# Save metrics
# =========================
metrics_json = {
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "accuracy": accuracy
}

metrics_path = os.path.join(MODEL_DIR, "token_eval_metrics.json")

with open(metrics_path, "w") as f:
    json.dump(metrics_json, f, indent=4)

print("Metrics saved:", metrics_path)