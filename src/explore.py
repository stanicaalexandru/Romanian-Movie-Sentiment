"""First look at the raw data: size, class balance, problems, review length.

Run with:  python src/explore.py
"""

import matplotlib.pyplot as plt

from config import FIGURES_DIR, LABEL_NAMES, SPLITS
from data_loading import load_split

COLORS = {0: "#f47230", 1: "#257de0"}


def print_summary(name, data):
    """Print the numbers that decide what has to be cleaned."""
    text = data["text"].fillna("")
    print(f"\n=== {name} ===")
    print(f"reviews:            {len(data)}")
    for label, label_name in LABEL_NAMES.items():
        count = (data["label"] == label).sum()
        print(f"{label_name}:           {count} ({count / len(data):.1%})")
    print(f"missing text:       {data['text'].isna().sum()}")
    print(f"duplicated text:    {data['text'].dropna().duplicated().sum()}")
    print(f"with HTML <br>:     {text.str.contains('<br').sum()}")
    print(f"with diacritics:    {text.str.contains('[ăâîșțşţ]').sum()}")
    print(f"median word count:  {word_counts(data).median():.0f}")


def word_counts(data):
    """Number of words in every review that has text."""
    return data["text"].dropna().str.split().str.len()


def style(axis):
    """Keep the axes quiet, so that the data stands out."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)


def plot_class_balance(splits):
    """Bar chart with the number of negative and positive reviews per split."""
    figure, axis = plt.subplots(figsize=(6, 4))
    width = 0.36
    for label, label_name in LABEL_NAMES.items():
        counts = [(data["label"] == label).sum() for data in splits.values()]
        offset = (label - 0.5) * (width + 0.02)
        positions = [i + offset for i in range(len(splits))]
        bars = axis.bar(positions, counts, width, color=COLORS[label], label=label_name)
        axis.bar_label(bars, padding=3)
    axis.set_xticks(range(len(splits)), list(splits))
    axis.set_ylabel("Number of reviews")
    axis.set_title("Class balance in the raw data", loc="left")
    axis.margins(y=0.15)
    axis.legend(frameon=False)
    style(axis)
    save(figure, "class_balance.png")


def plot_review_length(data):
    """Histogram of the review length in words."""
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.hist(word_counts(data), bins=range(0, 260, 10), color=COLORS[1], rwidth=0.92)
    axis.set_xlabel("Words per review")
    axis.set_ylabel("Number of reviews")
    axis.set_title("Review length in the raw train split", loc="left")
    style(axis)
    save(figure, "review_length.png")


def save(figure, file_name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / file_name, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    raw = {name: load_split(name) for name in SPLITS}
    for split_name, split_data in raw.items():
        print_summary(split_name, split_data)

    train_texts = set(raw["train"]["text"].dropna())
    shared = raw["test"]["text"].isin(train_texts).sum()
    print(f"\ntest reviews that also appear in train: {shared}")

    plot_class_balance(raw)
    plot_review_length(raw["train"])
    print(f"figures saved in {FIGURES_DIR}")
