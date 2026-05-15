# Movie Review Classifier: TF-IDF + Logistic Regression

A three-class text classifier (positive review, negative review, or not-a-review) that scored 0.927 on a held-out Kaggle leaderboard using nothing fancier than TF-IDF features and multinomial logistic regression. Built deliberately with classical methods, no hyperparameter sweeps, no ensembles, no deep learning, to see how far disciplined bag-of-words modeling can go on a real text classification problem.

📝 [Project writeup](https://uazhlt-ms-program.github.io/ling-539-competition-2026/sdavidkyle/class-competition)

## The problem

70,317 short text snippets, three labels: positive review (1), negative review (2), or not a review at all (0). The "not a review" class outnumbered each sentiment class roughly 2:1, so naively optimizing accuracy would favor a model that just predicted class 0 a lot. Class imbalance needed real handling, not just a higher accuracy target.

## How it works

```
raw text -> HTML cleanup -> TF-IDF (1-2 grams) -> Logistic Regression -> 3-class prediction
```

- Preprocessing: strip HTML, lowercase, normalize whitespace. Deliberately minimal, see findings below.
- Features: TF-IDF on word unigrams and bigrams, sublinear TF scaling, `min_df=2`, capped at 100k features. The vectorizer is fit on training data only to prevent vocabulary leakage from the dev set.
- Model: scikit-learn `LogisticRegression` with `C=5.0`, multinomial softmax, `class_weight='balanced'` to handle the imbalanced classes automatically.
- Eval: 80/20 train/dev split with a fixed seed; final model retrained on all training data before generating the Kaggle submission.

## Findings worth noting

Aggressive preprocessing hurt performance. An earlier version stripped stopwords and replaced URLs, phone numbers, and emails with placeholder tokens. Dev accuracy dropped from 93.4% to 91.6%. The "stopwords" being filtered included *not*, *but*, *however*, words that carry real signal for a bag-of-words sentiment model. Lesson: aggressive cleaning isn't free, and the standard NLTK stopword list is wrong for sentiment tasks.

Logistic regression cleanly beat the Naive Bayes baseline by 3 points (93.4% vs 90.4% dev accuracy). The independence assumption that Naive Bayes makes is especially bad here, since bigrams are by construction *not* independent of their constituent unigrams.

The bottleneck is bag-of-words itself. Error analysis (below) shows that the remaining errors are mostly cases where word order, contrast, or long-range sentiment shifts matter, exactly what a bag-of-words model can't represent.

## Results

Held-out development set (80/20 split, 14k examples):

| Class           | Precision | Recall |   F1 |
| --------------- | --------: | -----: | ---: |
| Not a review    |      0.97 |   0.98 | 0.97 |
| Positive review |      0.90 |   0.89 | 0.90 |
| Negative review |      0.91 |   0.90 | 0.91 |
| Overall         |           |        | 0.93 |

Final Kaggle leaderboard score: 0.92702

## Where the model fails

Examining the dev set's misclassifications surfaced three failure modes that the architecture itself can't fix:

Mixed sentiment: the review describes negative aspects before pivoting to an overall positive opinion. Bag-of-words averages it all together:

> *"okay, so ghoulies 4 is kind of bad... but i forget to mention how funny this film is. it is so campy"* (labeled positive, predicted negative)

Sparse signal: short reviews give the model almost nothing to work with:

> *"this is one of my all-time favorites. early christian bale-- great actor!"* (labeled positive, predicted not-a-review)

Long-range negation: the review opens positively and turns negative midway, but the early positive vocabulary dominates the feature vector:

> *"this show is awesome and we have been enjoying it thoroughly... i don't agree with the homosexual content"* (labeled negative, predicted positive)

A model with even minimal sequence awareness (a CNN over word embeddings, or a small transformer encoder) would likely fix most of these. That's the natural next project, not the next iteration of this one.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook movie_review_classifier.ipynb
```

Run all cells in order. The final cell writes predictions to `submission.csv`.

### Data

`train.csv` and `test.csv` are not included, since the competition data was private. To reproduce, place those files at the repo root with columns `ID`, `TEXT`, `LABEL`.

## Repository structure

```
.
├── movie_review_classifier.ipynb   # Full pipeline: load -> clean -> TF-IDF -> train -> eval -> predict
├── submission.csv                  # Final Kaggle submission
├── requirements.txt
└── README.md
```

