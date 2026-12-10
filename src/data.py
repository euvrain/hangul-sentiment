"""Download and clean NSMC (Naver Sentiment Movie Corpus).

NSMC: 200k Korean movie reviews from Naver Movies, labeled 0 (negative) / 1 (positive).
Source: https://github.com/e9t/nsmc (150k train, 50k test).

Usage:
    python -m src.data            # downloads to data/raw, writes data/processed/{train,val,test}.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_URL = "https://raw.githubusercontent.com/e9t/nsmc/master/"
FILES = {"train": "ratings_train.txt", "test": "ratings_test.txt"}
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
SEED = 42


def download() -> dict[str, Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, name in FILES.items():
        path = RAW_DIR / name
        if not path.exists():
            print(f"Downloading {name} ...")
            urlretrieve(BASE_URL + name, path)
        paths[split] = path
    return paths


def load_raw(path: Path) -> pd.DataFrame:
    # Tab separated: id, document, label. quoting=3 keeps stray quote characters in reviews.
    return pd.read_csv(path, sep="\t", quoting=3, dtype={"id": str, "document": str, "label": int})


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["document"] = df["document"].fillna("").str.strip()
    return df[df["document"] != ""].reset_index(drop=True)


def main(val_size: float = 0.1) -> None:
    paths = download()
    train_raw = load_raw(paths["train"])
    test_raw = load_raw(paths["test"])

    train = clean(train_raw)
    test = clean(test_raw)

    # Drop exact duplicate reviews inside train so the same text cannot sit in both train and val.
    # The test set is left as-is (minus empty rows) so results stay comparable to published NSMC numbers.
    n_before = len(train)
    train = train.drop_duplicates(subset="document").reset_index(drop=True)
    n_dupes = n_before - len(train)

    train, val = train_test_split(train, test_size=val_size, stratify=train["label"], random_state=SEED)

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in {"train": train, "val": val, "test": test}.items():
        frame.to_csv(PROC_DIR / f"{name}.csv", index=False)

    stats = {
        "raw_train": len(train_raw),
        "raw_test": len(test_raw),
        "empty_removed_train": len(train_raw) - n_before,
        "empty_removed_test": len(test_raw) - len(test),
        "duplicates_removed_train": n_dupes,
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "positive_rate_train": round(float(train["label"].mean()), 4),
        "positive_rate_test": round(float(test["label"].mean()), 4),
        "median_chars_train": int(train["document"].str.len().median()),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-size", type=float, default=0.1)
    main(parser.parse_args().val_size)
