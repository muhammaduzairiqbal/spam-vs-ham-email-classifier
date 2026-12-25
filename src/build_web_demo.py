"""Inject the CSV dataset and evaluation report into the offline web demo.

This keeps ``index.html`` standalone while guaranteeing that the browser demo
uses exactly the same messages and deterministic train/test split as Python.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from spam_classifier import build_report, load_dataset, stratified_split


def replace_between_markers(html: str, name: str, value: object) -> str:
    pattern = re.compile(
        rf"(/\* {name}_START \*/).*?(/\* {name}_END \*/)", re.DOTALL
    )
    replacement = rf"\1 {json.dumps(value, ensure_ascii=False)} \2"
    updated, count = pattern.subn(replacement, html, count=1)
    if count != 1:
        raise RuntimeError(f"Could not find {name} markers in index.html")
    return updated


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset_path = root / "data" / "messages.csv"
    messages = load_dataset(dataset_path)
    train, test = stratified_split(messages, test_ratio=0.25, seed=42)
    train_set = set(train)
    dataset_for_web = [
        {
            "label": message.label,
            "text": message.text,
            "split": "train" if message in train_set else "test",
        }
        for message in messages
    ]
    # Guard against accidental duplicate rows making split membership ambiguous.
    if len(set(messages)) != len(messages):
        raise RuntimeError("Dataset contains duplicate label/text rows")
    if sum(item["split"] == "train" for item in dataset_for_web) != len(train):
        raise RuntimeError("Train split injection check failed")
    if sum(item["split"] == "test" for item in dataset_for_web) != len(test):
        raise RuntimeError("Test split injection check failed")

    report = build_report(dataset_path)
    index_path = root / "index.html"
    html = index_path.read_text(encoding="utf-8")
    html = replace_between_markers(html, "DATASET", dataset_for_web)
    html = replace_between_markers(html, "REPORT", report)
    index_path.write_text(html, encoding="utf-8")
    print(
        f"Injected {len(dataset_for_web)} messages "
        f"({len(train)} train, {len(test)} test) into {index_path}"
    )


if __name__ == "__main__":
    main()
