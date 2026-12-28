"""Paths and constants shared by all the scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
FIGURES_DIR = ROOT / "reports" / "figures"

# RoSent: Romanian product and movie reviews, 0 = negative, 1 = positive
DATASET_URL = (
    "https://raw.githubusercontent.com/dumitrescustefan/Romanian-Transformers/"
    "examples/examples/sentiment_analysis/ro/{split}.csv"
)
SPLITS = ("train", "test")
LABEL_NAMES = {0: "negative", 1: "positive"}
