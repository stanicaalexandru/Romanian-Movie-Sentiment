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

## Text preprocessing

`src/preprocess.py` saves three versions of every review, so that we can measure
which one helps the models most:

| Version | How | "filmele", "placut" become | Different words in train |
|---|---|---|---|
| words | NLTK tokenizer, without stopwords | filmele, placut | 42,704 |
| stems | words + NLTK Snowball stemmer | film, placut | 25,800 |
| lemmas | spaCy `ro_core_news_sm`, without stopwords | film, place | 35,653 |

Choices made for sentiment analysis:

- Negations and intensifiers (nu, nici, fara, foarte, prea...) stay in the text,
  although NLTK lists them as stopwords. Without them, "nu e bun" equals "e bun".
- "n-am" is rewritten as "nu am", otherwise the negation would be lost.
- Digits stay, because of ratings such as "nota 10".

The spaCy model was trained on text with diacritics and our reviews have none, so
some lemmas are wrong or incomplete: "ingrozitoare" is not reduced to "ingrozitor".

These are the lemmas that separate the two classes best in train. "risipa 62.7×"
means that the share of negative reviews containing it is 62.7 times higher than
the share of positive ones. Only words found in at least 50 reviews are included.

![Words specific to each class](reports/figures/top_words.png)

## Baseline: TF-IDF + Logistic Regression

`src/baseline.py` turns every review into TF-IDF weights and trains a Logistic
Regression on each version of the text. Results on the validation set:

| Text | Single words: accuracy | macro F1 | Words and pairs: accuracy | macro F1 |
|---|---|---|---|---|
| raw text | 87.6% | 0.874 | 87.4% | 0.871 |
| words | 87.3% | 0.871 | 88.3% | 0.881 |
| **stems** | 87.3% | 0.871 | **89.0%** | **0.888** |
| lemmas | 87.0% | 0.868 | 88.0% | 0.878 |

A model that always answers "positive" gets 55.1% accuracy and 0.355 macro F1.

- Pairs such as "nu bun" help once the stopwords are gone.
- The versions are close: validation has 1,750 reviews, so differences of about one
  percentage point can be luck.
- The best model gets 94.3% on train and 89.0% on validation, so it overfits a
  little. Tuning its regularization is the next step.
- It recognises 92% of the positive reviews, but only 85% of the negative ones.
  Some of the missed ones are ironic: "e un film foarte bun. recomandat celor care
  sufera de insomie".

![Confusion matrix](reports/figures/baseline_confusion_matrix.png)

## Model comparison and tuning

`src/tune_models.py` tunes three models on the stems. Every combination of settings
is scored with 5-fold cross-validation on train, then the best one of each model is
checked on validation:

| Model | Cross-validation macro F1 | Validation macro F1 | Validation accuracy |
|---|---|---|---|
| Baseline before tuning | 0.867 | 0.888 | 89.0% |
| Naive Bayes | 0.872 ± 0.006 | 0.891 | 89.3% |
| **Logistic Regression** | **0.878 ± 0.009** | 0.883 | 88.5% |
| Linear SVM | 0.877 ± 0.008 | 0.886 | 88.8% |

- The three models are practically tied: the differences are smaller than the
  variation between folds.
- Tuning helps in cross-validation (0.867 to 0.878), but not on validation (0.888 to
  0.883). The gain is too small to be sure that it is real.
- All three prefer groups of up to three words.
- Logistic Regression is kept for the next steps. It has the best cross-validation
  score, its word weights are easy to explain, and it gives probabilities.

Classic models seem to stop at about 0.88. They count words without understanding
the sentence, so the next step is a model that reads the context: BERT.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
python -m spacy download ro_core_news_sm

python src/data_loading.py    # download the data
python src/explore.py         # print statistics, save the figures
python src/prepare_data.py    # clean, filter and split the data
python src/preprocess.py      # words, stems and lemmas (a few minutes)
python src/explore_words.py   # most specific words per class
python src/baseline.py        # TF-IDF + Logistic Regression
python src/tune_models.py     # compare and tune three models (a few minutes)

python -m pytest              # run the tests
```

## Progress

- [x] Data loading and first exploration
- [x] Cleaning and movie review selection
- [x] Text preprocessing (NLTK, spaCy)
- [x] TF-IDF baseline (scikit-learn)
- [x] Classic model comparison and tuning
- [ ] Romanian BERT (Hugging Face)
- [ ] Final evaluation and error analysis
