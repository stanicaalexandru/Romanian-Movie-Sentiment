"""Paths and constants shared by all the scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

# RoSent: Romanian product and movie reviews, 0 = negative, 1 = positive
DATASET_URL = (
    "https://raw.githubusercontent.com/dumitrescustefan/Romanian-Transformers/"
    "examples/examples/sentiment_analysis/ro/{split}.csv"
)
SPLITS = ("train", "test")
LABEL_NAMES = {0: "negative", 1: "positive"}

# Share of the train split kept aside for choosing between models
VALIDATION_SIZE = 0.15
# Fixed seed, so that every run gives the same split
RANDOM_STATE = 42
