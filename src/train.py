"""Fine-tune a Korean transformer on NSMC with the Hugging Face Trainer.

Run this on a GPU (Colab T4 is enough). Mixed precision turns on automatically when CUDA is available.

Usage:
    python -m src.train --model klue/roberta-base
    python -m src.train --model klue/bert-base
    python -m src.train --model beomi/KcELECTRA-base-v2022

Each run saves the best checkpoint (by validation F1) to models/<short-name>/,
then scores it on the test set with src.evaluate.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.metrics import score

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
LABELS = {0: "negative", 1: "positive"}


class ReviewDataset(torch.utils.data.Dataset):
    """Pre-tokenized reviews. Padding happens per batch in the collator (dynamic padding),
    which is much faster than padding everything to max_len because NSMC reviews are short."""

    def __init__(self, texts, labels, tokenizer, max_len: int):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def short_name(model_name: str) -> str:
    return model_name.rstrip("/").split("/")[-1]


def compute_metrics(eval_pred):
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    s = score(labels, preds)
    return {"accuracy": s["accuracy"], "f1": s["f1"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="klue/roberta-base")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="Use only N train rows (quick debugging)")
    p.add_argument("--out", default=None, help="Output dir (default models/<short-name>)")
    args = p.parse_args()

    set_seed(args.seed)
    name = short_name(args.model)
    out_dir = Path(args.out) if args.out else ROOT / "models" / name

    train = pd.read_csv(PROC_DIR / "train.csv")
    val = pd.read_csv(PROC_DIR / "val.csv")
    if args.limit:
        train = train.sample(n=min(args.limit, len(train)), random_state=args.seed)
        val = val.sample(n=min(max(args.limit // 5, 32), len(val)), random_state=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=2,
        id2label=LABELS,
        label2id={v: k for k, v in LABELS.items()},
    )

    train_ds = ReviewDataset(train["document"], train["label"], tokenizer, args.max_len)
    val_ds = ReviewDataset(val["document"], val["label"], tokenizer, args.max_len)

    # Warmup as a step count: transformers v5 removed `warmup_ratio`, and an int works in every version.
    total_steps = math.ceil(len(train_ds) / args.batch_size) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=100,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=2,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )

    t0 = time.perf_counter()
    trainer.train()
    train_minutes = (time.perf_counter() - t0) / 60

    val_metrics = trainer.evaluate()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    meta = {
        "model": args.model,
        "epochs_run": round(trainer.state.epoch, 2),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "val_accuracy": round(val_metrics["eval_accuracy"], 4),
        "val_f1": round(val_metrics["eval_f1"], 4),
        "train_minutes": round(train_minutes, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "hyperparameters": {k: v for k, v in vars(args).items() if k not in {"out"}},
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    # Score on the held-out test set.
    from src.evaluate import evaluate_model

    evaluate_model(out_dir, train_meta=meta)


if __name__ == "__main__":
    main()
