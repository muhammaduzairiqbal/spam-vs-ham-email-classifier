"""Automated tests for the Spam vs. Ham classifier.

Run from the project root with:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spam_classifier import (  # noqa: E402
    MultinomialNaiveBayes,
    build_report,
    extract_features,
    load_dataset,
    stratified_split,
    tokenize,
)


class SpamClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.messages = load_dataset(ROOT / "data" / "messages.csv")
        cls.train, cls.test = stratified_split(cls.messages, test_ratio=0.25, seed=42)
        cls.model = MultinomialNaiveBayes(alpha=1.0).fit(cls.train)

    def test_dataset_is_balanced(self) -> None:
        labels = [message.label for message in self.messages]
        self.assertEqual(len(self.messages), 160)
        self.assertEqual(labels.count("ham"), 80)
        self.assertEqual(labels.count("spam"), 80)

    def test_split_is_deterministic_and_stratified(self) -> None:
        train_again, test_again = stratified_split(
            self.messages, test_ratio=0.25, seed=42
        )
        self.assertEqual(self.train, train_again)
        self.assertEqual(self.test, test_again)
        self.assertEqual(len(self.train), 120)
        self.assertEqual(len(self.test), 40)
        self.assertEqual(sum(m.label == "ham" for m in self.test), 20)
        self.assertEqual(sum(m.label == "spam" for m in self.test), 20)

    def test_tokenization_and_features(self) -> None:
        tokens = tokenize("FREE prize!!! Claim $5,000 now, winner.")
        self.assertIn("free", tokens)
        self.assertIn("prize", tokens)
        self.assertIn("claim", tokens)
        self.assertIn("000", tokens)
        features = extract_features("free cash prize")
        self.assertEqual(features["free"], 1)
        self.assertEqual(features["free cash"], 1)
        self.assertEqual(features["cash prize"], 1)

    def test_obvious_spam_is_classified_as_spam(self) -> None:
        message = (
            "Congratulations! Claim your free cash prize now. "
            "Enter your bank details before this limited offer expires."
        )
        self.assertEqual(self.model.predict(message), "spam")

    def test_obvious_ham_is_classified_as_ham(self) -> None:
        message = (
            "Hi Ahmed, please bring the project report to tomorrow's "
            "department meeting in the library."
        )
        self.assertEqual(self.model.predict(message), "ham")

    def test_empty_input_is_handled_by_model(self) -> None:
        probabilities = self.model.predict_proba("")
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=12)
        self.assertEqual(set(probabilities), {"ham", "spam"})

    def test_probabilities_sum_to_one(self) -> None:
        probabilities = self.model.predict_proba(
            "Your account statement and meeting report are ready."
        )
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=12)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in probabilities.values()))

    def test_evaluation_metrics_are_generated(self) -> None:
        report = build_report(ROOT / "data" / "messages.csv")
        metrics = report["metrics"]
        confusion = metrics["confusion_matrix"]
        self.assertEqual(sum(confusion.values()), 40)
        for key in ("accuracy", "precision_spam", "recall_spam", "f1_spam"):
            self.assertGreaterEqual(metrics[key], 0.0)
            self.assertLessEqual(metrics[key], 1.0)
        self.assertEqual(report["split"]["train_messages"], 120)
        self.assertEqual(report["split"]["test_messages"], 40)


if __name__ == "__main__":
    unittest.main()
