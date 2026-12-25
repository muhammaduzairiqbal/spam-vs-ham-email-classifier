"""Spam vs. Ham email classifier.

A small, dependency-free Multinomial Naive Bayes implementation for an NLP
coursework demonstration. The same tokenisation, feature extraction, smoothing,
and deterministic split are mirrored by the offline web demo in ``index.html``.

The included CSV is a built-in demonstration dataset. It is intentionally
labelled as such: results on it show that the pipeline works, but they are not
evidence of performance on a large real-world email corpus.
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

LABELS = ("ham", "spam")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "i", "in", "is", "it", "of", "on", "or", "our", "that", "the",
    "this", "to", "we", "will", "with", "you", "your",
}


@dataclass(frozen=True)
class Message:
    label: str
    text: str


def tokenize(text: str) -> list[str]:
    """Lowercase text and return meaningful word/number tokens.

    Punctuation is removed, one-character tokens are dropped, and a small
    English stop-word list is applied. Numbers are retained because amounts,
    percentages, and short codes can be useful spam signals.
    """

    return [
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if len(token) >= 2 and token not in STOP_WORDS
    ]


def extract_features(text: str) -> Counter[str]:
    """Return unigram and adjacent-bigram count features."""

    tokens = tokenize(text)
    features: Counter[str] = Counter(tokens)
    features.update(f"{left} {right}" for left, right in zip(tokens, tokens[1:]))
    return features


def load_dataset(path: str | Path) -> list[Message]:
    """Load and validate a ``label,text`` CSV dataset."""

    messages: list[Message] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["label", "text"]:
            raise ValueError("Dataset must have exactly two columns: label,text")
        for row_number, row in enumerate(reader, start=2):
            label = (row["label"] or "").strip().lower()
            text = (row["text"] or "").strip()
            if label not in LABELS:
                raise ValueError(f"Invalid label on CSV row {row_number}: {label!r}")
            if not text:
                raise ValueError(f"Empty message on CSV row {row_number}")
            messages.append(Message(label=label, text=text))
    if not messages:
        raise ValueError("Dataset is empty")
    return messages


def stratified_split(
    messages: Sequence[Message], test_ratio: float = 0.25, seed: int = 42
) -> tuple[list[Message], list[Message]]:
    """Create a deterministic, class-balanced train/test split."""

    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")

    rng = random.Random(seed)
    train: list[Message] = []
    test: list[Message] = []
    for label in LABELS:
        class_messages = [message for message in messages if message.label == label]
        rng.shuffle(class_messages)
        test_count = max(1, round(len(class_messages) * test_ratio))
        test.extend(class_messages[:test_count])
        train.extend(class_messages[test_count:])
    return train, test


class MultinomialNaiveBayes:
    """Multinomial Naive Bayes over word and bigram counts.

    Laplace (add-one) smoothing prevents an unseen word from making an entire
    class probability zero. Log probabilities are used to avoid numerical
    underflow when many word probabilities are multiplied together.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.class_counts: Counter[str] = Counter()
        self.feature_counts: dict[str, Counter[str]] = {
            label: Counter() for label in LABELS
        }
        self.total_features: Counter[str] = Counter()
        self.vocabulary: set[str] = set()

    def fit(self, messages: Iterable[Message]) -> "MultinomialNaiveBayes":
        self.class_counts.clear()
        self.feature_counts = {label: Counter() for label in LABELS}
        self.total_features.clear()
        self.vocabulary.clear()

        for message in messages:
            if message.label not in LABELS:
                raise ValueError(f"Unknown label: {message.label}")
            features = extract_features(message.text)
            self.class_counts[message.label] += 1
            self.feature_counts[message.label].update(features)
            self.total_features[message.label] += sum(features.values())
            self.vocabulary.update(features)

        if any(self.class_counts[label] == 0 for label in LABELS):
            raise ValueError("Training data must contain both ham and spam examples")
        return self

    def _feature_log_probability(self, feature: str, label: str) -> float:
        numerator = self.feature_counts[label][feature] + self.alpha
        denominator = self.total_features[label] + self.alpha * len(self.vocabulary)
        return math.log(numerator / denominator)

    def predict_proba(self, text: str) -> dict[str, float]:
        if not self.vocabulary:
            raise RuntimeError("Model has not been trained")

        features = extract_features(text)
        total_messages = sum(self.class_counts.values())
        log_scores: dict[str, float] = {}
        for label in LABELS:
            score = math.log(self.class_counts[label] / total_messages)
            score += sum(
                count * self._feature_log_probability(feature, label)
                for feature, count in features.items()
            )
            log_scores[label] = score

        # Softmax in a numerically stable way.
        maximum = max(log_scores.values())
        exponentials = {
            label: math.exp(score - maximum) for label, score in log_scores.items()
        }
        total = sum(exponentials.values())
        return {label: exponentials[label] / total for label in LABELS}

    def predict(self, text: str) -> str:
        probabilities = self.predict_proba(text)
        return max(LABELS, key=lambda label: probabilities[label])

    def top_indicative_features(self, text: str, label: str, limit: int = 6) -> list[dict]:
        """Return features that most support ``label`` over the other class."""

        if label not in LABELS:
            raise ValueError(f"Unknown label: {label}")
        other = "spam" if label == "ham" else "ham"
        contributions = []
        for feature, count in extract_features(text).items():
            difference = self._feature_log_probability(
                feature, label
            ) - self._feature_log_probability(feature, other)
            contribution = count * difference
            if contribution > 0:
                contributions.append(
                    {
                        "feature": feature,
                        "count": count,
                        "contribution": contribution,
                    }
                )
        return sorted(
            contributions, key=lambda item: item["contribution"], reverse=True
        )[:limit]


def evaluate(
    model: MultinomialNaiveBayes, messages: Sequence[Message]
) -> dict:
    """Evaluate with spam as the positive class."""

    confusion = {
        "true_positive": 0,   # spam predicted as spam
        "false_positive": 0,  # ham predicted as spam
        "true_negative": 0,   # ham predicted as ham
        "false_negative": 0,  # spam predicted as ham
    }
    errors = []
    for message in messages:
        predicted = model.predict(message.text)
        if message.label == "spam" and predicted == "spam":
            confusion["true_positive"] += 1
        elif message.label == "ham" and predicted == "spam":
            confusion["false_positive"] += 1
        elif message.label == "ham" and predicted == "ham":
            confusion["true_negative"] += 1
        else:
            confusion["false_negative"] += 1
        if predicted != message.label:
            errors.append(
                {
                    "actual": message.label,
                    "predicted": predicted,
                    "text": message.text,
                    "probabilities": model.predict_proba(message.text),
                }
            )

    tp = confusion["true_positive"]
    fp = confusion["false_positive"]
    tn = confusion["true_negative"]
    fn = confusion["false_negative"]
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "accuracy": accuracy,
        "precision_spam": precision,
        "recall_spam": recall,
        "f1_spam": f1,
        "confusion_matrix": confusion,
        "errors": errors,
    }


def build_report(dataset_path: str | Path) -> dict:
    """Train on the deterministic split and return a JSON-ready report."""

    messages = load_dataset(dataset_path)
    train, test = stratified_split(messages, test_ratio=0.25, seed=42)
    model = MultinomialNaiveBayes(alpha=1.0).fit(train)
    evaluation = evaluate(model, test)
    class_counts = Counter(message.label for message in messages)
    train_counts = Counter(message.label for message in train)
    test_counts = Counter(message.label for message in test)
    return {
        "dataset": {
            "description": "Built-in demonstration dataset (not a large real-world corpus)",
            "total_messages": len(messages),
            "ham_messages": class_counts["ham"],
            "spam_messages": class_counts["spam"],
        },
        "split": {
            "method": "Deterministic stratified split",
            "seed": 42,
            "test_ratio": 0.25,
            "train_messages": len(train),
            "test_messages": len(test),
            "train_ham": train_counts["ham"],
            "train_spam": train_counts["spam"],
            "test_ham": test_counts["ham"],
            "test_spam": test_counts["spam"],
        },
        "model": {
            "algorithm": "Multinomial Naive Bayes",
            "features": "Word unigrams and adjacent bigrams (counts)",
            "smoothing": "Laplace smoothing, alpha = 1.0",
            "vocabulary_size": len(model.vocabulary),
        },
        "metrics": {
            key: evaluation[key]
            for key in (
                "accuracy",
                "precision_spam",
                "recall_spam",
                "f1_spam",
                "confusion_matrix",
            )
        },
        "test_errors": evaluation["errors"],
    }


def format_report(report: dict) -> str:
    metrics = report["metrics"]
    confusion = metrics["confusion_matrix"]
    lines = [
        "Spam vs. Ham Email Classifier — evaluation report",
        "=" * 52,
        f"Dataset: {report['dataset']['description']}",
        (
            f"Messages: {report['dataset']['total_messages']} "
            f"({report['dataset']['ham_messages']} ham, "
            f"{report['dataset']['spam_messages']} spam)"
        ),
        (
            f"Split: {report['split']['train_messages']} train / "
            f"{report['split']['test_messages']} test "
            f"(stratified, seed {report['split']['seed']})"
        ),
        f"Vocabulary features: {report['model']['vocabulary_size']}",
        "",
        f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)",
        f"Precision (spam): {metrics['precision_spam']:.4f}",
        f"Recall (spam):    {metrics['recall_spam']:.4f}",
        f"F1 score (spam):  {metrics['f1_spam']:.4f}",
        "",
        "Confusion matrix (rows = actual, columns = predicted)",
        "                 Predicted ham    Predicted spam",
        (
            f"Actual ham       {confusion['true_negative']:>13}    "
            f"{confusion['false_positive']:>14}"
        ),
        (
            f"Actual spam      {confusion['false_negative']:>13}    "
            f"{confusion['true_positive']:>14}"
        ),
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    report_data = build_report(root / "data" / "messages.csv")
    print(format_report(report_data))
    print(json.dumps(report_data, indent=2))
