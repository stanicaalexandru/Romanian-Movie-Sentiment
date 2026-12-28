"""Download the RoSent dataset and load it into pandas.

Run with:  python src/data_loading.py
"""

from urllib.request import urlretrieve

import pandas as pd

from config import DATASET_URL, RAW_DIR, SPLITS


def download_split(split):
    """Download one split, unless it is already on disk. Returns its path."""
    path = RAW_DIR / f"{split}.csv"
    if path.exists():
        return path

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {split}.csv ...")
    # Save under a temporary name, so an interrupted download is not reused
    temporary = path.with_suffix(".part")
    urlretrieve(DATASET_URL.format(split=split), temporary)
    temporary.replace(path)
    return path


def load_split(split):
    """Return one raw split as a DataFrame with the columns text and label."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}, expected one of {SPLITS}")
    # The first column of the CSV is only a row number, so it is skipped
    return pd.read_csv(download_split(split), usecols=["text", "label"])


if __name__ == "__main__":
    for name in SPLITS:
        data = load_split(name)
        print(f"\n{name}: {len(data)} reviews")
        print(data.head(3))
