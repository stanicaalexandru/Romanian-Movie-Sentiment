"""Tune three classic models with cross-validation and compare them.

Run with:  python src/tune_models.py   (takes a few minutes)
"""

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from baseline import build_model, build_vectorizer
from config import MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from evaluation import plot_confusion_matrix, score
from preprocess import load_preprocessed

# The best text version found by baseline.py
TEXT_VERSION = "stems"

# For every model, the settings to try
MODELS = {
    "Naive Bayes": (
        MultinomialNB(),
        {"classifier__alpha": [0.03, 0.1, 0.3, 1.0]},
    ),
    "Logistic Regression": (
        LogisticRegression(max_iter=1000),
        {"classifier__alpha": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]},
    ),
    "Linear SVM": (
        LinearSVC(random_state=RANDOM_STATE),
        {"classifier__C": [0.03, 0.1, 0.3, 1.0]},
    ),
}
VECTORIZER_SETTINGS = {
    "tfidf__ngram_range": [(1, 1), (1, 2), (1, 3)],
    "tfidf__min_df": [2, 3, 5],
}
# The same five parts for every model, so the comparison is fair
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def tune(classifier, settings, texts, labels):
    """Try every combination of settings with 5-fold cross-validation."""
    pipeline = Pipeline([("tfidf", build_vectorizer(1)), ("classifier", classifier)])
    search = GridSearchCV(
        pipeline,
        {**VECTORIZER_SETTINGS, **settings},
        scoring="f1_macro",
        cv=FOLDS,
        n_jobs=-1,
    )
    return search.fit(texts, labels)


def describe(settings):
    """Short text for the results table: ngram_range=(1, 2), min_df=3, ..."""
    return ", ".join(f"{name.split('__')[1]}={value}" for name, value in settings.items())


if __name__ == "__main__":
    train = load_preprocessed("train")
    validation = load_preprocessed("validation")

    untuned = cross_val_score(
        build_model(2), train[TEXT_VERSION], train["label"], scoring="f1_macro", cv=FOLDS
    )
    print(f"baseline before tuning, cross-validation macro F1: {untuned.mean():.3f}")

    rows = []
    searches = {}
    for name, (classifier, settings) in MODELS.items():
        print(f"Tuning {name} ...")
        search = tune(classifier, settings, train[TEXT_VERSION], train["label"])
        searches[name] = search
        predictions = search.predict(validation[TEXT_VERSION])
        rows.append({
            "model": name,
            "cv_f1_macro": search.best_score_,
            "cv_std": search.cv_results_["std_test_score"][search.best_index_],
            **score(validation["label"], predictions),
            "best_settings": describe(search.best_params_),
        })

    results = pd.DataFrame(rows)
    print("\n" + results.round(3).to_string(index=False))
    results.round(4).to_csv(REPORTS_DIR / "tuning_results.csv", index=False)

    # Cross-validation uses all of train, so it is steadier than one validation set
    best_name = results.loc[results["cv_f1_macro"].idxmax(), "model"]
    best_model = searches[best_name].best_estimator_
    print(f"\nbest in cross-validation: {best_name}")
    plot_confusion_matrix(
        validation["label"],
        best_model.predict(validation[TEXT_VERSION]),
        f"{best_name} (tuned), validation",
        "tuned_confusion_matrix.png",
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "classic_model.joblib")
    print(f"model saved in {MODELS_DIR}")
