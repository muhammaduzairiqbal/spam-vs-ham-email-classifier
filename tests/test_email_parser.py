"""Automated tests for .txt/.eml upload parsing and validation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from email_parser import (  # noqa: E402
    MAX_UPLOAD_BYTES,
    parse_email_bytes,
    parse_email_file,
    strip_html,
    validate_upload,
)
from spam_classifier import MultinomialNaiveBayes, load_dataset, stratified_split  # noqa: E402


class EmailParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        messages = load_dataset(ROOT / "data" / "messages.csv")
        train, _ = stratified_split(messages, test_ratio=0.25, seed=42)
        cls.model = MultinomialNaiveBayes(alpha=1.0).fit(train)

    def test_eml_sample_parses_headers_and_strips_html(self) -> None:
        parsed = parse_email_file(ROOT / "samples" / "spam-example.eml")
        self.assertIn("Prize Centre", parsed.sender)
        self.assertIn("free cash prize", parsed.subject.lower())
        self.assertIn("bank details", parsed.body.lower())
        self.assertNotIn("<strong>", parsed.body)
        self.assertEqual(self.model.predict(parsed.classification_text), "spam")

    def test_txt_sample_parses_headers_and_body(self) -> None:
        parsed = parse_email_file(ROOT / "samples" / "ham-example.txt")
        self.assertIn("Department Office", parsed.sender)
        self.assertIn("project report", parsed.subject.lower())
        self.assertIn("department meeting", parsed.body.lower())
        self.assertEqual(self.model.predict(parsed.classification_text), "ham")

    def test_multipart_eml_prefers_plain_text(self) -> None:
        raw = b"""From: Library <library@example.edu>
Subject: Book renewal reminder
MIME-Version: 1.0
Content-Type: multipart/alternative; boundary="demo-boundary"

--demo-boundary
Content-Type: text/plain; charset="utf-8"

Your library book is due tomorrow. Please renew it online.

--demo-boundary
Content-Type: text/html; charset="utf-8"

<p>HTML version should not replace the plain text.</p>

--demo-boundary--
"""
        parsed = parse_email_bytes(raw, "library.eml")
        self.assertIn("library book", parsed.body.lower())
        self.assertNotIn("HTML version", parsed.body)

    def test_strip_html_removes_scripts_and_decodes_entities(self) -> None:
        cleaned = strip_html(
            "<script>alert('x')</script><p>Fees &amp; forms</p><p>Due tomorrow</p>"
        )
        self.assertEqual(cleaned, "Fees & forms\nDue tomorrow")

    def test_upload_validation_rejects_bad_type_empty_and_large_files(self) -> None:
        self.assertEqual(validate_upload("email.EML", 100), ".eml")
        with self.assertRaisesRegex(ValueError, "Only .txt and .eml"):
            validate_upload("email.pdf", 100)
        with self.assertRaisesRegex(ValueError, "empty"):
            validate_upload("email.txt", 0)
        with self.assertRaisesRegex(ValueError, "1 MB"):
            validate_upload("email.txt", MAX_UPLOAD_BYTES + 1)

    def test_empty_email_content_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "No readable"):
            parse_email_bytes(b"From: Someone\nSubject:\n\n", "empty.txt")


if __name__ == "__main__":
    unittest.main()
