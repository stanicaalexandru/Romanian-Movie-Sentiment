"""Decide whether a review is about a movie or about a product.

RoSent has no column for this, so the decision is based on keywords.
"""

import re

# Whole words only: "filmeaza" (a phone that records video) must not match
MOVIE_WORDS = re.compile(
    r"\b(?:film|filmu|filmul|filmului|filme|filmele|filmelor"
    r"|actor|actorul|actorului|actori|actorii|actorilor|actrita|actritei"
    r"|regizor|regizorul|regizorului|regia|scenariu|scenariul|scenariului"
    r"|personaj|personajul|personajului|personaje|personajele|personajelor"
    r"|cinematografi\w*)\b"
)
PRODUCT_WORDS = re.compile(
    r"\b(?:telefon|telefonul|telefonului|tableta|tabletei|laptop|laptopul"
    r"|televizorul|frigider|frigiderul|produs|produsul|produsului"
    r"|baterie|bateria|bateriei|procesor|procesorul|rezolutie|rezolutia"
    r"|garantie|garantia|livrare|livrarea|emag|samsung|gb)\b"
)


def is_movie_review(text):
    """True if the review mentions movies at least as often as products."""
    text = text.lower()
    movie_count = len(MOVIE_WORDS.findall(text))
    product_count = len(PRODUCT_WORDS.findall(text))
    return movie_count > 0 and movie_count >= product_count
