from sklearn.naive_bayes import MultinomialNB

from tune_models import describe, tune


def test_describe_hides_the_pipeline_step_names():
    settings = {"classifier__alpha": 0.1, "tfidf__min_df": 2}
    assert describe(settings) == "alpha=0.1, min_df=2"


def test_tune_returns_a_trained_model():
    texts = ["film excelent", "film groaznic"] * 20
    labels = [1, 0] * 20
    search = tune(MultinomialNB(), {"classifier__alpha": [0.1, 1.0]}, texts, labels)
    assert list(search.predict(["excelent", "groaznic"])) == [1, 0]
