# Fake News Detection: word importance vs. writing style

Final project of my M.Sc. in Data Science, AI & Digital Business (March 2025).

**Full write-up:** [Writing style vs. word importance in fake news detection (paper, PDF)](./Writing%20Style%20vs%20Word%20Importance_Fake%20News_NLP%20project.pdf). It explains the methodology, results and business implications in detail; the results below are the ones reported in the paper.

## Question

Can a handful of writing-style features detect fake news almost as well as a full word-based model?

## Data

About 44,700 labelled news articles.

## Two pipelines

- **Word importance:** TF-IDF with 5,000 terms (`Word importance-Fake news detector...ipynb`)
- **Writing style:** 5 linguistic features (`Writing style-Fake news detector...ipynb`)

## Results

| Model | F1 |
|---|---|
| TF-IDF (5,000 terms) | 99.85% |
| Writing style (5 features) | 92.4% |

The near-perfect TF-IDF score is flagged in the project as a possible sign of overfitting to vocabulary specific to this dataset.

## Tools

Python, pandas, scikit-learn, NLP preprocessing

## How to run

Both notebooks download the data themselves from Kaggle with `kagglehub` ("Fake News Detection" by B. Jikadara, a copy of the ISOT dataset, CC BY 4.0), so no local files are needed.

**Google Colab (no installation):**

- Writing style model: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Luisdapardo/Fake-news-detection/blob/main/Writing%20style-Fake%20news%20detector%20Luis%20David%20Pardo%20Pedraza.ipynb)
- Word importance model: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Luisdapardo/Fake-news-detection/blob/main/Word%20importance-Fake%20news%20detector%20Luis%20David%20Pardo%20Pedraza.ipynb)

Open a notebook and choose Runtime → Run all. The first cell installs the packages the notebook needs. In the word importance notebook the hyperparameter search is optional (`RUN_SEARCH = False` by default) because it takes about 5 hours on free Colab; the final model uses the hyperparameters found by the original search.

**Locally:**

```bash
pip install -r requirements.txt
jupyter notebook
```

Tested from a fresh Colab session on 12 December 2026: same data and split. With newer library versions (mainly XGBoost) the test F1 was 92.56% (writing style) and 99.87% (word importance), compared with 92.37% and 99.85% in the original run.
