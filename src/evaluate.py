"""Score a fine-tuned model on the NSMC test set: accuracy, F1, confusion matrix, speed, and errors.

Usage:
    python -m src.evaluate --model-dir models/roberta-base
    python -m src.evaluate --compare          # builds results/comparison.md from every results/*.json

Outputs per model (in results/):
    <name>.json               metrics + latency
    <name>_errors.csv         every misclassified test review with the model's confidence
    <name>_error_sample.csv   50 random errors with auto flags and an empty `category` column to fill in by hand
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.metrics import save, score

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


@torch.no_grad()
def predict(model, tokenizer, texts, device, batch_size=256, max_len=128):
    probs = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i : i + batch_size], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
        logits = model(**batch).logits
        probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


@torch.no_grad()
def latency_ms(model, tokenizer, texts, device, n=300):
    """Average milliseconds to classify one review at batch size 1 (what a live API would see)."""
    sample = texts[:n]
    for t in sample[:10]:  # warm up
        model(**tokenizer(t, return_tensors="pt").to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in sample:
        model(**tokenizer(t, truncation=True, max_length=128, return_tensors="pt").to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / len(sample)


def auto_flags(text: str) -> str:
    """Rough tags to speed up manual error analysis. They are hints, not labels."""
    flags = []
    if re.search(r"[ㅋㅎ]{2,}", text):
        flags.append("laughter(ㅋㅋ/ㅎㅎ)")
    if re.search(r"[ㅠㅜ]{1,}", text):
        flags.append("crying(ㅠㅠ)")
    if re.search(r"(지만|는데|그래도|하지만|그러나)", text):
        flags.append("contrast(지만/는데)")
    if re.search(r"(안 |않|못 |없)", text):
        flags.append("negation")
    if len(text) <= 10:
        flags.append("very_short")
    if re.search(r"\d+\s*점|[0-9]+/10", text):
        flags.append("score_mentioned")
    if re.search(r"[a-zA-Z]{3,}", text):
        flags.append("english")
    return ", ".join(flags)


def evaluate_model(model_dir: Path, train_meta: dict | None = None) -> dict:
    model_dir = Path(model_dir)
    name = model_dir.name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    if device.type == "cuda":
        model = model.half()

    test = pd.read_csv(PROC_DIR / "test.csv")
    texts = test["document"].tolist()

    t0 = time.perf_counter()
    prob_pos = predict(model, tokenizer, texts, device)
    batch_seconds = time.perf_counter() - t0
    pred = (prob_pos >= 0.5).astype(int)

    if train_meta is None and (model_dir / "train_meta.json").exists():
        train_meta = json.loads((model_dir / "train_meta.json").read_text())

    results = {
        "model": (train_meta or {}).get("model", name),
        "test": score(test["label"], pred),
        "ms_per_review_batch1": round(latency_ms(model, tokenizer, texts, device), 2),
        "reviews_per_second_batched": round(len(texts) / batch_seconds, 1),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "train": train_meta,
    }
    save(results, RESULTS / f"{name}.json")

    test = test.assign(pred=pred, prob_positive=prob_pos.round(4))
    test["confidence"] = np.where(pred == 1, prob_pos, 1 - prob_pos).round(4)
    errors = test[test["label"] != test["pred"]].sort_values("confidence", ascending=False)
    errors.to_csv(RESULTS / f"{name}_errors.csv", index=False, encoding="utf-8-sig")

    sample = errors.sample(n=min(50, len(errors)), random_state=42).copy()
    sample["auto_flags"] = sample["document"].map(auto_flags)
    sample["category"] = ""  # fill by hand: sarcasm, slang, mixed, mislabeled, needs_context, ...
    sample[["id", "document", "label", "pred", "confidence", "auto_flags", "category"]].to_csv(
        RESULTS / f"{name}_error_sample.csv", index=False, encoding="utf-8-sig"
    )
    print(f"{name}: accuracy {results['test']['accuracy']}, F1 {results['test']['f1']}, {len(errors)} errors")
    return results


def compare() -> None:
    """Write results/comparison.md: one row per model, baseline first."""
    rows = []
    for path in sorted(RESULTS.glob("*.json")):
        if path.name == "data_stats.json":
            continue
        r = json.loads(path.read_text())
        t = r["test"]
        rows.append({
            "Model": r["model"],
            "Accuracy": t["accuracy"],
            "F1": t["f1"],
            "Precision": t["precision"],
            "Recall": t["recall"],
            "ms / review": r.get("ms_per_review_batch1", r.get("ms_per_review_cpu")),
            "Params (M)": r.get("params_millions", "-"),
            "Train (min)": (r.get("train") or {}).get("train_minutes", round(r.get("train_seconds", 0) / 60, 1)),
        })
    df = pd.DataFrame(rows).sort_values("Accuracy")
    md = df.to_markdown(index=False)
    (RESULTS / "comparison.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--compare", action="store_true")
    args = p.parse_args()
    if args.compare:
        compare()
    else:
        evaluate_model(args.model_dir)
