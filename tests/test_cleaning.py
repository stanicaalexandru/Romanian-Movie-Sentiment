import pytest

from cleaning import clean_text, duplicate_key


@pytest.mark.parametrize("tag", ["<br />", "< br / >", "<br>", "br />", "</ p>"])
def test_html_tags_are_removed(tag):
    assert clean_text(f"un film bun. {tag} merita vazut") == "un film bun. merita vazut"


def test_links_are_removed():
    assert clean_text("vezi https://exemplu.ro/film aici") == "vezi aici"


def test_whitespace_is_collapsed():
    assert clean_text("  film\n\nbun  ") == "film bun"


def test_emoticons_are_kept():
    assert clean_text("il ador <3 :)") == "il ador <3 :)"


def test_duplicates_ignore_case_and_punctuation():
    assert duplicate_key("Film bun!!!") == duplicate_key("film, bun")
