"""Build the clean train, validation and test sets from the raw data.

Run with:  python src/prepare_data.py
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from cleaning import clean_text, duplicate_key
from config import PROCESSED_DIR, RANDOM_STATE, VALIDATION_SIZE
from data_loading import load_split
from movie_filter import is_movie_review


def clean_split(name):
    """Clean one raw split and print how many reviews are left after each step."""
    data = load_split(name)
    print(f"\n=== {name} ===")
    print(f"raw reviews:               {len(data)}")

    data = data.dropna(subset=["text"]).copy()
    data["text"] = data["text"].map(clean_text)
    data = data[data["text"] != ""]
    print(f"after removing empty text: {len(data)}")

    data = data[data["text"].map(is_movie_review)].copy()
    print(f"after keeping only movies: {len(data)}")

    data["key"] = data["text"].map(duplicate_key)
    # The same text with both labels tells the model nothing, so drop every copy
    labels_per_text = data.groupby("key")["label"].transform("nunique")
    data = data[labels_per_text == 1].drop_duplicates("key")
    print(f"after removing duplicates: {len(data)}")
    return data


def build_datasets():
    """Return the final train, validation and test sets."""
    train = clean_split("train")
    test = clean_split("test")

    # A review seen in training must not be used to measure the model
    leaked = train["key"].isin(set(test["key"]))
    train = train[~leaked]
    print(f"\nremoved from train because they are also in test: {leaked.sum()}")

    # Stratify: both parts keep the same share of positive reviews
    train, validation = train_test_split(
        train,
        test_size=VALIDATION_SIZE,
        stratify=train["label"],
        random_state=RANDOM_STATE,
    )
    datasets = {"train": train, "validation": validation, "test": test}
    return {name: data[["text", "label"]] for name, data in datasets.items()}


def load_processed(name):
    """Load a set saved by this script: train, validation or test."""
    path = PROCESSED_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, run src/prepare_data.py first")
    return pd.read_csv(path)


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    row = "{:<11} {:>7} {:>9} {:>9}"
    final = build_datasets()
    print("\n" + row.format("set", "reviews", "negative", "positive"))
    for set_name, reviews in final.items():
        reviews.to_csv(PROCESSED_DIR / f"{set_name}.csv", index=False, encoding="utf-8")
        positive = reviews["label"].mean()
        print(row.format(
            set_name, len(reviews), f"{1 - positive:.1%}", f"{positive:.1%}"
        ))
    print(f"\nsaved in {PROCESSED_DIR}")
