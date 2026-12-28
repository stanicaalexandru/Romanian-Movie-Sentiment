import pytest

from movie_filter import is_movie_review


@pytest.mark.parametrize("text", [
    "un film excelent, il recomand",
    "Actorii au jucat slab",
    "filmul incepe cu un telefon in miez de noapte",
])
def test_movie_reviews_are_kept(text):
    assert is_movie_review(text)


@pytest.mark.parametrize("text", [
    "frigider silentios, foarte multumit",
    "telefonul filmeaza foarte bine",
    "tableta buna pentru filme, bateria tine mult",
])
def test_product_reviews_are_rejected(text):
    assert not is_movie_review(text)
