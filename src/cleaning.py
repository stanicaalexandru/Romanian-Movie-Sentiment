"""Basic text cleaning, applied before any other step."""

import re

# <br />, <p>, and the broken variants found in the data: "< br / >", "br />"
HTML_TAG = re.compile(r"<\s*/?\s*(?:br|p|i|b)?\s*/?\s*>|\bbr\s*/\s*>")
URL = re.compile(r"(?:https?://|www\.)\S+")
WHITESPACE = re.compile(r"\s+")
NOT_LETTER_OR_DIGIT = re.compile(r"[\W_]+")


def clean_text(text):
    """Remove HTML tags and links, then collapse repeated whitespace."""
    text = HTML_TAG.sub(" ", text)
    text = URL.sub(" ", text)
    return WHITESPACE.sub(" ", text).strip()


def duplicate_key(text):
    """Reduce a review to its words, so "Film bun!!!" equals "film bun"."""
    return NOT_LETTER_OR_DIGIT.sub(" ", text.lower()).strip()
