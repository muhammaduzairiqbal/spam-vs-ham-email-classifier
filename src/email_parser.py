"""Parse uploaded .txt/.eml email files for the Spam vs. Ham classifier.

The browser demo mirrors this behaviour in JavaScript. This dependency-free
Python module makes the upload logic testable and reusable from the terminal.
Only the subject and body are used for classification; sender metadata is
returned for display and is not treated as a model feature.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from pathlib import Path

MAX_UPLOAD_BYTES = 1_000_000  # 1 MB classroom-safe limit
ALLOWED_EXTENSIONS = {".txt", ".eml"}


@dataclass(frozen=True)
class ParsedEmail:
    filename: str
    sender: str
    subject: str
    body: str

    @property
    def classification_text(self) -> str:
        return "\n".join(part for part in (self.subject, self.body) if part).strip()


def validate_upload(filename: str, size_bytes: int) -> str:
    """Validate an upload name/size and return its lowercase extension."""
    extension = Path(filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Only .txt and .eml email files are supported.")
    if size_bytes <= 0:
        raise ValueError("The selected file is empty.")
    if size_bytes > MAX_UPLOAD_BYTES:
        raise ValueError("The selected file is larger than the 1 MB upload limit.")
    return extension


def strip_html(value: str) -> str:
    """Convert simple HTML email content to readable plain text."""
    without_blocks = re.sub(
        r"<(script|style)\b[^>]*>.*?</\1>", " ", value, flags=re.IGNORECASE | re.DOTALL
    )
    with_breaks = re.sub(
        r"<\s*(br|/p|/div|/li|/tr)\s*/?>", "\n", without_blocks, flags=re.IGNORECASE
    )
    text = re.sub(r"<[^>]+>", " ", with_breaks)
    text = html.unescape(text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _decode_payload(part) -> str:
    payload = part.get_payload(decode=True)
    if payload is None:
        raw = part.get_payload()
        return raw if isinstance(raw, str) else ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def _message_body(message) -> str:
    if message.is_multipart():
        plain_parts: list[str] = []
        html_parts: list[str] = []
        for part in message.walk():
            if part.get_content_maintype() == "multipart":
                continue
            if part.get_content_disposition() == "attachment":
                continue
            if part.get_content_type() == "text/plain":
                plain_parts.append(_decode_payload(part))
            elif part.get_content_type() == "text/html":
                html_parts.append(strip_html(_decode_payload(part)))
        body = "\n".join(part.strip() for part in plain_parts if part.strip())
        if body:
            return body
        return "\n".join(part.strip() for part in html_parts if part.strip())
    body = _decode_payload(message)
    if message.get_content_type() == "text/html":
        return strip_html(body)
    return body.strip()


def _parse_text_file(text: str, filename: str) -> ParsedEmail:
    sender = ""
    subject = ""
    body_lines: list[str] = []
    in_headers = True
    for line in text.splitlines():
        if in_headers:
            match = re.match(r"^(From|Subject)\s*:\s*(.*)$", line, re.IGNORECASE)
            if match:
                if match.group(1).lower() == "from":
                    sender = match.group(2).strip()
                else:
                    subject = match.group(2).strip()
                continue
            if not line.strip() and (sender or subject):
                in_headers = False
                continue
            in_headers = False
        body_lines.append(line)
    body = "\n".join(body_lines).strip()
    if "<" in body and ">" in body:
        body = strip_html(body)
    return ParsedEmail(filename=filename, sender=sender, subject=subject, body=body)


def parse_email_bytes(data: bytes, filename: str) -> ParsedEmail:
    """Parse raw uploaded bytes after applying the upload validation rules."""
    extension = validate_upload(filename, len(data))
    if extension == ".txt":
        parsed = _parse_text_file(data.decode("utf-8", errors="replace"), filename)
    else:
        message = BytesParser(policy=policy.default).parsebytes(data)
        parsed = ParsedEmail(
            filename=filename,
            sender=str(message.get("From", "")).strip(),
            subject=str(message.get("Subject", "")).strip(),
            body=_message_body(message).strip(),
        )
    if not parsed.classification_text:
        raise ValueError("No readable email subject or body was found in the file.")
    return parsed


def parse_email_file(path: str | Path) -> ParsedEmail:
    file_path = Path(path)
    return parse_email_bytes(file_path.read_bytes(), file_path.name)
