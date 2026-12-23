import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from torchvision.transforms import (
    CenterCrop,
    ColorJitter,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    RandomRotation,
    Resize,
    ToTensor,
)
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    Trainer,
    TrainingArguments,
)

# --- Configuration ---
DATA_DIR = "./mango_data"
MODEL_CHECKPOINT = "google/vit-base-patch16-224-in21k"
HF_REPO_ID = "artha-agastya/mango-pest-classifier"
EPOCHS = 25
BATCH_SIZE = 16
LEARNING_RATE = 5e-5


class TransformBatch:
    """Top-level picklable transform wrapper for Python 3.14 forkserver workers."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, batch):
        batch["pixel_values"] = [
            self.transform(img.convert("RGB")) for img in batch["image"]
        ]
        del batch["image"]
        return batch


def collate_fn(examples):
    pixel_values = torch.stack([ex["pixel_values"] for ex in examples])
    labels_tensor = torch.tensor([ex["label"] for ex in examples], dtype=torch.long)
    return {"pixel_values": pixel_values, "labels": labels_tensor}


def compute_metrics(eval_pred):
    logits, y_true = eval_pred
    y_pred = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


def main():
    # 1. Load dataset from folder structure
    dataset = load_dataset("imagefolder", data_dir=DATA_DIR)

    if "validation" not in dataset and "test" not in dataset:
        split = dataset["train"].train_test_split(
            test_size=0.2, stratify_by_column="label", seed=42
        )
        train_ds, eval_ds = split["train"], split["test"]
        test_ds = None
    else:
        train_ds = dataset["train"]
        eval_ds = dataset.get("validation", dataset.get("test"))
        test_ds = dataset.get("test") if "validation" in dataset else None

    labels = train_ds.features["label"].names
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for i, label in enumerate(labels)}
    print(f"Detected {len(labels)} classes: {labels}")

    # 2. Image processor & transforms
    image_processor = AutoImageProcessor.from_pretrained(MODEL_CHECKPOINT)
    normalize = Normalize(
        mean=image_processor.image_mean, std=image_processor.image_std
    )

    size = (
        image_processor.size["shortest_edge"]
        if "shortest_edge" in image_processor.size
        else (image_processor.size["height"], image_processor.size["width"])
    )

    train_transforms = Compose([
        RandomResizedCrop(size),
        RandomHorizontalFlip(),
        RandomRotation(15),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ToTensor(),
        normalize,
    ])

    val_transforms = Compose([
        Resize(size),
        CenterCrop(size),
        ToTensor(),
        normalize,
    ])

    train_ds = train_ds.with_transform(TransformBatch(train_transforms))
    eval_ds = eval_ds.with_transform(TransformBatch(val_transforms))
    if test_ds is not None:
        test_ds = test_ds.with_transform(TransformBatch(val_transforms))

    # 3. Model initialization
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_CHECKPOINT,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # 4. Training arguments
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    training_args = TrainingArguments(
        output_dir="./mango-pest-outputs",
        hub_model_id=HF_REPO_ID,
        remove_unused_columns=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        warmup_steps=0.1,
        weight_decay=0.01,
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        dataloader_num_workers=4,  # Set to 0 if your HPC node restricts subprocesses
        seed=42,
        push_to_hub=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=collate_fn,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=image_processor,
        compute_metrics=compute_metrics,
    )

    # 5. Train, evaluate, and push to Hugging Face Hub
    trainer.train()

    val_metrics = trainer.evaluate()
    print("Validation metrics (best checkpoint):", val_metrics)

    if test_ds is not None:
        test_metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
        print("Test metrics (best checkpoint):", test_metrics)

    trainer.push_to_hub(commit_message="Upload fine-tuned Mango Pest classifier")
    print(f"Model live at: https://huggingface.co/{HF_REPO_ID}")


if __name__ == "__main__":
    main()