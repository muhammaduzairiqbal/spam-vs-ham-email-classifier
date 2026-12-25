"""Train, evaluate, and optionally classify one message from the terminal.

Examples:
    python3 src/train_evaluate.py
    python3 src/train_evaluate.py --message "Claim your free cash prize now"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spam_classifier import (
    MultinomialNaiveBayes,
    build_report,
    format_report,
    load_dataset,
    stratified_split,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--message", help="Optional email/message text to classify")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    dataset_path = root / "data" / "messages.csv"
    report = build_report(dataset_path)

    (root / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (root / "metrics.txt").write_text(format_report(report), encoding="utf-8")
    print(format_report(report))

    if args.message:
        messages = load_dataset(dataset_path)
        train, _ = stratified_split(messages, test_ratio=0.25, seed=42)
        model = MultinomialNaiveBayes(alpha=1.0).fit(train)
        probabilities = model.predict_proba(args.message)
        prediction = model.predict(args.message)
        print(f"Message: {args.message}")
        print(f"Prediction: {prediction.upper()}")
        print(f"Spam probability: {probabilities['spam'] * 100:.2f}%")
        print(f"Ham probability:  {probabilities['ham'] * 100:.2f}%")
        print("Top indicative features:")
        for item in model.top_indicative_features(args.message, prediction):
            print(f"  - {item['feature']} (count {item['count']})")


if __name__ == "__main__":
    main()
