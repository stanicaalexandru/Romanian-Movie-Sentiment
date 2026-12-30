import pytest

from baseline import build_model, build_vectorizer
from evaluation import score


def test_score_when_everything_is_predicted_positive():
    result = score([0, 0, 1, 1], [1, 1, 1, 1])
    assert result["accuracy"] == 0.5
    assert result["f1_negative"] == 0
    assert result["f1_macro"] == pytest.approx(1 / 3)


def test_vectorizer_keeps_one_digit_ratings():
    vectorizer = build_vectorizer(1).fit(["nota 2"] * 3)
    assert "2" in vectorizer.get_feature_names_out()


def test_vectorizer_builds_word_pairs():
    vectorizer = build_vectorizer(2).fit(["nu bun"] * 3)
    assert "nu bun" in vectorizer.get_feature_names_out()


def test_model_learns_obvious_words():
    model = build_model(1)
    model.fit(["film excelent", "film groaznic"] * 10, [1, 0] * 10)
    assert list(model.predict(["excelent", "groaznic"])) == [1, 0]
