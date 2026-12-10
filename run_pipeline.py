"""Run: clean -> measure agreement -> resolve labels -> train -> report."""
import argparse
from pathlib import Path

import pandas as pd

from src.sentiment_pipeline import annotation, cleaning, model


def main(csv_path: str, report_path: str, queue_path: str) -> None:
    raw = pd.read_csv(csv_path)
    clean, stats = cleaning.clean_dataset(raw)

    kappa = annotation.cohens_kappa(clean["annotator_a"], clean["annotator_b"])
    raw_agree = round((clean["annotator_a"] == clean["annotator_b"]).mean(), 3)
    gold, queue = annotation.resolve_labels(clean)

    Path(queue_path).parent.mkdir(parents=True, exist_ok=True)
    queue.to_csv(queue_path, index=False)

    _, res = model.train_and_evaluate(gold)

    lines = [
        "# Sentiment Annotation Pipeline Report", "",
        "## Data cleaning", "",
        *[f"- {k.replace('_', ' ')}: {v}" for k, v in stats.items()],
        "", "## Annotator agreement", "",
        f"- Raw agreement: {raw_agree}",
        f"- Cohen's kappa: {kappa}",
        f"- Agreed rows (gold): {len(gold)}",
        f"- Rows sent to adjudication queue: {len(queue)}",
        "", "### Where annotators disagree", "",
        annotation.confusion_between_annotators(clean).to_markdown(),
        "", "## Baseline classifier", "",
        f"- Train / test rows: {res['n_train']} / {res['n_test']}",
        f"- Majority-class baseline accuracy: {res['baseline_accuracy']}",
        f"- TF-IDF + logistic regression accuracy: {res['accuracy']}",
        f"- Macro F1: {res['macro_f1']}",
        "", "### Per-class metrics", "", res["report"].to_markdown(),
        "", "### Confusion matrix", "", res["confusion"].to_markdown(),
        "", "### Misclassified test examples", "",
        res["errors"].to_markdown(index=False) if not res["errors"].empty else "None.",
    ]
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text("\n".join(lines) + "\n")
    print(f"Report written to {report_path}; queue written to {queue_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Sentiment annotation pipeline")
    p.add_argument("--csv", default="data/reviews_raw.csv")
    p.add_argument("--report", default="reports/summary.md")
    p.add_argument("--queue", default="reports/adjudication_queue.csv")
    a = p.parse_args()
    main(a.csv, a.report, a.queue)
