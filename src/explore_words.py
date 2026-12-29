"""Find the words that separate positive reviews from negative ones.

Run with:  python src/explore_words.py
"""

from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd

from config import LABEL_NAMES
from explore import COLORS, save
from preprocess import load_preprocessed

MIN_REVIEWS = 50
TOP_WORDS = 12


def review_share(texts):
    """For every word, the share of reviews that contain it."""
    counts = Counter(word for text in texts for word in set(text.split()))
    return pd.Series(counts) / len(texts)


def word_ratios(data):
    """How many times more often each word appears in one class than in the other."""
    in_reviews = review_share(data["lemmas"]) * len(data)
    frequent = in_reviews[in_reviews >= MIN_REVIEWS].index
    shares = {
        label: review_share(data.loc[data["label"] == label, "lemmas"])
        .reindex(frequent)
        # A word missing from one class would mean a division by zero
        .fillna(1 / len(data))
        for label in LABEL_NAMES
    }
    return {0: shares[0] / shares[1], 1: shares[1] / shares[0]}


def plot_top_words(ratios):
    """One panel per class, with its most specific words."""
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharex=True)
    for axis, (label, label_name) in zip(axes, LABEL_NAMES.items()):
        top = ratios[label].nlargest(TOP_WORDS).iloc[::-1]
        bars = axis.barh(top.index, top.values, height=0.7, color=COLORS[label])
        axis.bar_label(bars, fmt="%.1f×", padding=3, fontsize=9)
        axis.set_title(f"More often in {label_name} reviews", loc="left", fontsize=11)
        axis.spines[["top", "right", "bottom"]].set_visible(False)
        axis.tick_params(left=False, bottom=False, labelbottom=False)
        axis.margins(x=0.12)
    save(figure, "top_words.png")


if __name__ == "__main__":
    # Only train is used: looking at test would influence our choices
    train_ratios = word_ratios(load_preprocessed("train"))
    for class_label, class_name in LABEL_NAMES.items():
        print(f"\n{class_name}:")
        print(train_ratios[class_label].nlargest(TOP_WORDS).round(1).to_string())
    plot_top_words(train_ratios)
