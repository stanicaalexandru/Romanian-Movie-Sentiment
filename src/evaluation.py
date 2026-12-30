"""Scores and plots used to judge every model in the same way."""

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
)

from config import LABEL_NAMES
from explore import save


def score(labels, predictions):
    """Accuracy, F1 for each class, and their average (macro F1)."""
    negative_f1, positive_f1 = f1_score(
        labels, predictions, average=None, labels=list(LABEL_NAMES), zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_negative": negative_f1,
        "f1_positive": positive_f1,
        "f1_macro": (negative_f1 + positive_f1) / 2,
    }


def plot_confusion_matrix(labels, predictions, title, file_name):
    """Show how many reviews of each class were classified right and wrong."""
    figure, axis = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        labels,
        predictions,
        display_labels=list(LABEL_NAMES.values()),
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    axis.set_title(title, loc="left", fontsize=11)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    save(figure, file_name)
