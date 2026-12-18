"""Draw the README figures from the saved results (no GPU or model needed).

Usage:
    python -m src.figures

Reads results/*.json and results/roberta-base_error_sample.csv, writes images/*.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
IMAGES = ROOT / "images"

MODELS = [("baseline", "TF-IDF + LR"), ("bert-base", "KLUE-BERT"), ("roberta-base", "KLUE-RoBERTa")]
COLORS = ["#B9B4C7", "#7FB8A4", "#E07BA3"]

# Categories from the hand-labeled error sample, grouped the way the README reads them
CATEGORY_LABELS = {
    "no_sentiment": ("No sentiment", "not a model mistake"),
    "label_noise": ("Label noise", "not a model mistake"),
    "off_topic": ("Off topic", "not a model mistake"),
    "needs_context": ("Needs context", "needs outside context"),
    "mixed": ("Mixed sentiment", "real failure"),
    "slang": ("Slang", "real failure"),
    "sarcasm": ("Sarcasm", "real failure"),
    "negation": ("Negation", "real failure"),
}
GROUP_COLORS = {"not a model mistake": "#B9B4C7", "needs outside context": "#7FB8A4", "real failure": "#E07BA3"}


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def model_comparison():
    acc = [load(n)["test"]["accuracy"] for n, _ in MODELS]
    f1 = [load(n)["test"]["f1"] for n, _ in MODELS]
    x = np.arange(len(MODELS))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    b1 = ax.bar(x - 0.18, acc, 0.36, label="Accuracy", color="#6C5B7B")
    b2 = ax.bar(x + 0.18, f1, 0.36, label="F1", color="#F4A6B8")
    ax.bar_label(b1, fmt="%.3f", fontsize=8, padding=2)
    ax.bar_label(b2, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, [label for _, label in MODELS])
    ax.set_ylim(0.84, 0.93)
    ax.set_ylabel("Test score (axis starts at 0.84)")
    ax.set_title("NSMC test set (49,997 reviews): baseline vs fine-tuned")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(IMAGES / "model_comparison.png", dpi=150)
    plt.close(fig)


def confusion_matrix():
    cm = np.array(load("roberta-base")["test"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="RdPu")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1], ["negative", "positive"])
    ax.set_yticks([0, 1], ["negative", "positive"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("KLUE-RoBERTa confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(IMAGES / "roberta_confusion_matrix.png", dpi=150)
    plt.close(fig)


def error_categories():
    sample = pd.read_csv(RESULTS / "roberta-base_error_sample.csv")
    counts = sample["category"].value_counts()
    order = sorted(counts.index, key=lambda c: (list(GROUP_COLORS).index(CATEGORY_LABELS[c][1]), -counts[c]))
    labels = [CATEGORY_LABELS[c][0] for c in order]
    colors = [GROUP_COLORS[CATEGORY_LABELS[c][1]] for c in order]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.barh(labels[::-1], [counts[c] for c in order][::-1], color=colors[::-1])
    ax.bar_label(bars, padding=3, fontsize=9)
    handles = [Patch(color=color, label=group) for group, color in GROUP_COLORS.items()]
    ax.legend(handles=handles, frameon=False, loc="lower right")
    ax.set_xlabel(f"Errors (out of {len(sample)} hand-labeled)")
    ax.set_title("Why KLUE-RoBERTa is still wrong: 50 test errors")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(IMAGES / "error_categories.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    IMAGES.mkdir(exist_ok=True)
    model_comparison()
    confusion_matrix()
    error_categories()
    print("Saved figures to", IMAGES)
