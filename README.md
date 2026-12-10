# Sentiment Annotation Pipeline

An end-to-end text labeling workflow in Python: clean messy review text, measure how well two annotators agree, separate trustworthy labels from disputed ones, and train a baseline sentiment classifier on the trusted labels.

I built it to show the data annotation and NLP data quality side of AI training work, from guidelines to model evaluation.

> **All data in this repository is synthetic.** The reviews are generated from templates by `scripts/generate_data.py`, and the two annotators' labels include simulated noise. No real reviews or customer data are used.

## What it does

1. **Cleans** raw text: removes HTML tags, collapses whitespace, lowercases, and drops empty rows, rows with a missing label, and duplicate texts.
2. **Measures annotator agreement** with raw agreement, Cohen's kappa and a table showing which labels the annotators confuse.
3. **Resolves labels**: rows where both annotators agree become gold labels. Disagreements go to an adjudication queue (`reports/adjudication_queue.csv`) and are kept out of training.
4. **Trains a baseline classifier** (TF-IDF with word pairs, plus logistic regression) and compares it with a majority-class baseline.
5. **Analyses errors** with per-class metrics, a confusion matrix and a list of misclassified examples.

Labelling rules live in [`docs/ANNOTATION_GUIDELINES.md`](docs/ANNOTATION_GUIDELINES.md).

## Project structure

```
sentiment-annotation-pipeline/
├── data/reviews_raw.csv                 # synthetic messy input
├── docs/ANNOTATION_GUIDELINES.md        # labels, rules and examples
├── scripts/generate_data.py             # recreates the dataset
├── src/sentiment_pipeline/
│   ├── cleaning.py                      # text cleaning and row filtering
│   ├── annotation.py                    # kappa, label resolution
│   └── model.py                         # baseline model and evaluation
├── tests/test_pipeline.py               # pytest unit tests
├── run_pipeline.py                      # entry point
└── reports/
    ├── summary.md                       # example report
    └── adjudication_queue.csv           # rows needing a third reviewer
```

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/generate_data.py   # optional: regenerate the data
python run_pipeline.py            # writes reports/summary.md
pytest                            # run the tests
```

Use your own file with `python run_pipeline.py --csv path/to/file.csv`. It needs the columns `review_id, text, annotator_a, annotator_b`.

## Example results (from the synthetic data)

| Measure | Value |
|---|---|
| Rows in / usable after cleaning | 715 / 669 |
| Raw annotator agreement | 0.825 |
| Cohen's kappa | 0.737 |
| Rows sent to adjudication | 117 |
| Majority-class baseline accuracy | 0.348 |
| Classifier accuracy (held-out test set) | 0.986 |

**Read the classifier score with care.** The text is built from a small set of templates, so the model finds it easy. A score this high says the pipeline works, not that the model would do well on real reviews. The more useful findings are on the annotation side: mixed reviews are where annotators disagree most, which is why the guidelines treat them as a special case.

## Skills shown

Python, Pandas, NumPy, scikit-learn, NLP text cleaning, data annotation and labeling, annotation guidelines, inter-annotator agreement, sentiment analysis, model evaluation, unit testing with pytest.

## Possible next steps

- Add a third annotator and resolve the queue by majority vote.
- Test the model on a small hand-labeled sample of real public reviews.
- Compare logistic regression with a naive Bayes baseline.

## License

MIT
