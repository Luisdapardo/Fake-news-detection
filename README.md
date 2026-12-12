# Fake News Detection: word importance vs. writing style

Final project of my M.Sc. in Data Science, AI & Digital Business (March 2025).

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
