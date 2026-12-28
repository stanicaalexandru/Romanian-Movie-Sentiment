# Romanian Movie Review Sentiment Analysis

A binary classifier that decides whether a Romanian movie review is positive or
negative. Course project for Natural Language Processing and Text Mining.

## Dataset

[RoSent](https://huggingface.co/datasets/ro_sent) contains Romanian product and
movie reviews, labelled 0 (negative) or 1 (positive). The code downloads it
automatically, so the data is not stored in this repository.

What the raw data looks like:

| | train | test |
|---|---|---|
| Reviews | 17,941 | 11,005 |
| Negative | 6,847 (38.2%) | 4,828 (43.9%) |
| Positive | 11,094 (61.8%) | 6,177 (56.1%) |
| Missing text | 290 | 0 |
| Duplicated text | 1,099 | 162 |
| Reviews with HTML `<br>` | 1,773 | 1,757 |

![Class balance](reports/figures/class_balance.png)
![Review length](reports/figures/review_length.png)

Problems to solve before training:

- Product reviews are mixed with the movie reviews and there is no column that
  separates them.
- 57 test reviews also appear in train, which would make the results look better
  than they are.
- The text has no diacritics, so any word list we use (such as stopwords) must
  have its diacritics removed too.
- Some of the reviews read like machine translations from English.

## Cleaning

`src/prepare_data.py` turns the raw data into the sets used for training:

| Step | train | test |
|---|---|---|
| Raw reviews | 17,941 | 11,005 |
| Remove reviews without text | 17,651 | 11,005 |
| Keep only movie reviews | 11,894 | 9,616 |
| Remove duplicates | 11,712 | 9,485 |
| Remove from train what is also in test | 11,662 | 9,485 |

HTML tags and links are removed from the text. Two reviews are duplicates if they
contain the same words, ignoring case and punctuation.

A review is kept if it mentions movie words (film, actor, regizor...) at least as
often as product words (telefon, baterie, livrare...). This is a simple rule, so
it makes mistakes in both directions: it loses movie reviews that never use one of
the movie words, and it keeps a few reviews of TVs that are "good for movies".

15% of train is then set aside for validation, with the same class balance:

| Set | Reviews | Negative | Positive |
|---|---|---|---|
| train | 9,912 | 44.9% | 55.1% |
| validation | 1,750 | 44.9% | 55.1% |
| test | 9,485 | 45.8% | 54.2% |

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt

python src/data_loading.py    # download the data
python src/explore.py         # print statistics, save the figures
python src/prepare_data.py    # clean, filter and split the data

python -m pytest              # run the tests
```

## Progress

- [x] Data loading and first exploration
- [x] Cleaning and movie review selection
- [ ] Text preprocessing (NLTK, spaCy)
- [ ] TF-IDF baseline (scikit-learn)
- [ ] Classic model comparison and tuning
- [ ] Romanian BERT (Hugging Face)
- [ ] Final evaluation and error analysis
