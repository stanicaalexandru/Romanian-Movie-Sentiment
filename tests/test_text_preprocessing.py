import pytest

from text_preprocessing import lemmatize, normalize, stem, tokenize


def test_diacritics_are_removed():
    assert normalize("Acțiune și poveste înduioșătoare") == "actiune si poveste induiosatoare"


@pytest.mark.parametrize("text", ["nu am ras", "n-am ras", "N-AM RAS!"])
def test_negation_is_kept(text):
    assert tokenize(text) == ["nu", "ras"]


def test_stopwords_and_punctuation_are_removed():
    assert tokenize("un film de actiune, cu multi actori") == ["film", "actiune", "actori"]


def test_ratings_are_kept():
    assert tokenize("nota 2") == ["nota", "2"]


def test_stem_gives_one_form():
    assert stem(["film", "filmul", "filmele"]) == ["film", "film", "film"]


def test_lemmatize_gives_one_list_per_review():
    # The exact lemmas depend on the spaCy model, so only stable facts are checked
    lemmas = list(lemmatize(["Un actor bun.", "n-am ras"]))
    assert len(lemmas) == 2
    assert "actor" in lemmas[0] and "un" not in lemmas[0]
    assert "nu" in lemmas[1]
