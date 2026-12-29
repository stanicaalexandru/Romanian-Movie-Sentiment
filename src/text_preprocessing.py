"""Turn a review into a list of normalised words, with NLTK or spaCy."""

import re
import unicodedata

import nltk
import spacy
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer

SPACY_MODEL = "ro_core_news_sm"

# NLTK lists these as stopwords, but they change the sentiment of a sentence:
# without "nu", the review "nu e bun" would look exactly like "e bun"
KEPT_WORDS = {"nu", "nici", "nimic", "nimeni", "fara", "foarte", "prea", "dar"}

# "n-am", "n-as", "n-are": the negation "nu", shortened before a vowel
SHORT_NEGATION = re.compile(r"\bn-(?=[aeiou])")

# Digits are kept, because "nota 10" and "nota 2" say a lot about a review
tokenizer = RegexpTokenizer(r"[^\W_]+")
stemmer = SnowballStemmer("romanian")


def remove_diacritics(text):
    """The reviews have no diacritics, so everything is brought to that form."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def normalize(text):
    """Lowercase, without diacritics, with "n-am" written as "nu am"."""
    return SHORT_NEGATION.sub("nu ", remove_diacritics(text.lower()))


def load_stopwords():
    """Romanian stopwords from NLTK, except the ones that carry sentiment."""
    try:
        words = stopwords.words("romanian")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = stopwords.words("romanian")
    return {remove_diacritics(word) for word in words} - KEPT_WORDS


STOPWORDS = load_stopwords()


def is_useful(word):
    """Reject stopwords and single letters, such as the "m" left from "m-am"."""
    return word not in STOPWORDS and (len(word) > 1 or word.isdigit())


def tokenize(text):
    """Split a review into words and drop the ones that are not useful."""
    return [word for word in tokenizer.tokenize(normalize(text)) if is_useful(word)]


def stem(words):
    """Cut the endings with the NLTK Snowball stemmer: filmele -> film."""
    return [stemmer.stem(word) for word in words]


def lemmatize(texts):
    """Yield the dictionary forms found by spaCy, one list for each review.

    spaCy looks at the whole sentence, so it needs the text, not the words.
    """
    # The parser and the entity recogniser are not needed and are slow
    nlp = spacy.load(SPACY_MODEL, disable=["parser", "ner"])
    for document in nlp.pipe((normalize(text) for text in texts), batch_size=128):
        yield [
            remove_diacritics(token.lemma_.lower())
            for token in document
            if token.text.isalnum() and is_useful(token.text)
        ]
