"""TF-IDF + logistic regression baseline.

Character n-grams are used instead of whitespace words because Korean is agglutinative:
particles and endings attach to stems (재밌다, 재밌네요, 재밌었음), so whole "words" rarely repeat
exactly. Character 1-3 grams capture shared stems without needing a morphological analyzer.

Usage:
    python -m src.baseline
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.metrics import save, score

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"


def main() -> None:
    train = pd.read_csv(PROC_DIR / "train.csv")
    val = pd.read_csv(PROC_DIR / "val.csv")
    test = pd.read_csv(PROC_DIR / "test.csv")

    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2, sublinear_tf=True, max_features=300_000),
        LogisticRegression(C=4.0, max_iter=2000),
    )

    t0 = time.perf_counter()
    model.fit(train["document"], train["label"])
    train_seconds = time.perf_counter() - t0

    val_pred = model.predict(val["document"])

    t0 = time.perf_counter()
    test_pred = model.predict(test["document"])
    infer_seconds = time.perf_counter() - t0

    # One review at a time, to match how src.evaluate times the transformers.
    sample = test["document"].tolist()[:300]
    t0 = time.perf_counter()
    for text in sample:
        model.predict([text])
    ms_batch1 = 1000 * (time.perf_counter() - t0) / len(sample)

    results = {
        "model": "TF-IDF (char 1-3) + logistic regression",
        "val": score(val["label"], val_pred),
        "test": score(test["label"], test_pred),
        "train_seconds": round(train_seconds, 1),
        "ms_per_review_batch1": round(ms_batch1, 2),
        "reviews_per_second_batched": round(len(test) / infer_seconds, 1),
        "device": "cpu",
    }
    save(results, ROOT / "results" / "baseline.json")

    wrong = test.assign(pred=test_pred)
    wrong = wrong[wrong["label"] != wrong["pred"]]
    wrong.to_csv(ROOT / "results" / "baseline_errors.csv", index=False)
    print(f"Test accuracy {results['test']['accuracy']}, F1 {results['test']['f1']}, {len(wrong)} errors")


if __name__ == "__main__":
    main()
