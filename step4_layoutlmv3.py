import os
import json
import torch
import numpy as np

from datasets import load_from_disk
from transformers import (
    LayoutLMv3ForTokenClassification,
    LayoutLMv3Processor,
    TrainingArguments,
    Trainer,
    default_data_collator
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "step3_tensor_dataset")
LABEL_JSON = os.path.join(BASE_DIR, "step1_processed/label_config.json")

OUTPUT_DIR = os.path.join(BASE_DIR, "models/layoutlmv3_finetuned")
BASE_MODEL = "microsoft/layoutlmv3-base"


with open(LABEL_JSON, "r", encoding="utf-8") as f:
    label_config = json.load(f)

label2id = {k: int(v) for k, v in label_config["label2id"].items()}
id2label = {int(k): v for k, v in label_config["id2label"].items()}


train_dataset = load_from_disk(os.path.join(DATA_DIR, "train"))
test_dataset = load_from_disk(os.path.join(DATA_DIR, "test"))


model = LayoutLMv3ForTokenClassification.from_pretrained(
    BASE_MODEL,
    num_labels=len(label2id),
    id2label=id2label,
    label2id=label2id
)

processor = LayoutLMv3Processor.from_pretrained(BASE_MODEL)


def compute_metrics(eval_pred):

    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=2)

    true_preds = []
    true_labels = []

    for pred, lab in zip(predictions, labels):
        for p, l in zip(pred, lab):
            if l != -100:
                true_preds.append(p)
                true_labels.append(l)

    true_preds = np.array(true_preds)
    true_labels = np.array(true_labels)

    accuracy = (true_preds == true_labels).mean()

    return {"accuracy": accuracy}


training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=10,
    learning_rate=3e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=10,
    save_total_limit=2,
    fp16=torch.cuda.is_available(),
    report_to="none",
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    data_collator=default_data_collator,
    compute_metrics=compute_metrics
)

trainer.train()

trainer.save_model(OUTPUT_DIR)

print("Model saved!")