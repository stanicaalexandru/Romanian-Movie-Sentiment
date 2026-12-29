"""Save three processed versions of every review: words, stems and lemmas.

Run with:  python src/preprocess.py   (takes a few minutes, because of spaCy)
"""

import pandas as pd

from config import PROCESSED_DIR
from prepare_data import load_processed
from text_preprocessing import lemmatize, stem, tokenize

SETS = ("train", "validation", "test")
VERSIONS = ("words", "stems", "lemmas")


def preprocess(data):
    """Add one column per version, with the words separated by spaces."""
    data = data.copy()
    words = data["text"].map(tokenize)
    data["words"] = words.map(" ".join)
    data["stems"] = words.map(stem).map(" ".join)
    data["lemmas"] = [" ".join(lemmas) for lemmas in lemmatize(data["text"])]
    return data


def load_preprocessed(name):
    """Load a set saved by this script: train, validation or test."""
    path = PROCESSED_DIR / f"{name}_preprocessed.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, run src/preprocess.py first")
    # A review reduced to the word "null" must stay text, not become a missing value
    return pd.read_csv(path, keep_default_na=False)


if __name__ == "__main__":
    for set_name in SETS:
        print(f"Preprocessing {set_name} ...")
        result = preprocess(load_processed(set_name))
        path = PROCESSED_DIR / f"{set_name}_preprocessed.csv"
        result.to_csv(path, index=False, encoding="utf-8")

        if set_name == "train":
            train = result

    print("\nDifferent words in train:")
    for version in VERSIONS:
        vocabulary = {word for text in train[version] for word in text.split()}
        print(f"  {version:<7} {len(vocabulary)}")

    print("\nExample:")
    for column in ("text", *VERSIONS):
        print(f"  {column:<7} {train[column].iloc[0][:90]}")
