"""First models: always "positive", then TF-IDF with Logistic Regression.

Run with:  python src/baseline.py
"""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from config import REPORTS_DIR
from evaluation import plot_confusion_matrix, score
from preprocess import VERSIONS, load_preprocessed


def build_vectorizer(max_words):
    """TF-IDF over single words, or also over groups of up to max_words words."""
    return TfidfVectorizer(
        # The default pattern drops one-character words, such as the 2 in "nota 2"
        token_pattern=r"\w+",
        ngram_range=(1, max_words),
        # Words found in fewer than 3 reviews are mostly names and typos
        min_df=3,
        # Ten times "bun" is not ten times more positive than one "bun"
        sublinear_tf=True,
    )


def build_model(max_words):
    """The pipeline learns the vocabulary from the training data only."""
    return make_pipeline(build_vectorizer(max_words), LogisticRegression(max_iter=1000))


def compare_text_versions(train, validation):
    """Train one model for every text version, with and without word pairs."""
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train["text"], train["label"])
    predictions = dummy.predict(validation["text"])
    rows = [{"text": "always positive", "max_words": "-",
             **score(validation["label"], predictions)}]

    for version in ("text", *VERSIONS):
        for max_words in (1, 2):
            model = build_model(max_words).fit(train[version], train["label"])
            predictions = model.predict(validation[version])
            rows.append({
                "text": version,
                "max_words": str(max_words),
                **score(validation["label"], predictions),
                "accuracy_on_train": model.score(train[version], train["label"]),
            })
    return pd.DataFrame(rows)


def print_strongest_words(model, count=10):
    """Show what the model learned: the words with the largest weights."""
    vectorizer, classifier = model[0], model[-1]
    weights = pd.Series(classifier.coef_[0], index=vectorizer.get_feature_names_out())
    print("\npushes towards negative:", ", ".join(weights.nsmallest(count).index))
    print("pushes towards positive:", ", ".join(weights.nlargest(count).index))


if __name__ == "__main__":
    train_set = load_preprocessed("train")
    validation_set = load_preprocessed("validation")

    results = compare_text_versions(train_set, validation_set)
    print(results.round(3).to_string(index=False, na_rep="-"))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(REPORTS_DIR / "baseline_results.csv", index=False)

    # The test set stays untouched until the final evaluation
    best = results.loc[results["f1_macro"].idxmax()]
    print(f"\nbest: {best['text']}, groups of up to {best['max_words']} words")
    best_model = build_model(int(best["max_words"]))
    best_model.fit(train_set[best["text"]], train_set["label"])
    print_strongest_words(best_model)
    plot_confusion_matrix(
        validation_set["label"],
        best_model.predict(validation_set[best["text"]]),
        "TF-IDF + Logistic Regression, validation",
        "baseline_confusion_matrix.png",
    )
