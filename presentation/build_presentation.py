"""Build the Spam vs. Ham Email Classifier presentation.

Usage:
    python3 presentation/build_presentation.py
    python3 presentation/build_presentation.py --presenter "Presenter Name"

Requires: python-pptx and Pillow.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
PRESENTATION_DIR = Path(__file__).resolve().parent
SCREENSHOTS = ROOT / "screenshots"
METRICS = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))

NAVY = RGBColor(0x07, 0x14, 0x26)
NAVY2 = RGBColor(0x0C, 0x23, 0x40)
INK = RGBColor(0x14, 0x22, 0x38)
MUTED = RGBColor(0x60, 0x70, 0x89)
AMBER = RGBColor(0xF5, 0xB9, 0x42)
AMBER_BG = RGBColor(0xFF, 0xF6, 0xDF)
RED = RGBColor(0xDC, 0x35, 0x45)
RED_BG = RGBColor(0xFF, 0xF0, 0xF1)
GREEN = RGBColor(0x14, 0x86, 0x5F)
GREEN_BG = RGBColor(0xEA, 0xF8, 0xF2)
BLUE = RGBColor(0x24, 0x77, 0xD4)
SKY = RGBColor(0xED, 0xF4, 0xFF)
LINE = RGBColor(0xDC, 0xE4, 0xEF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF3, 0xF6, 0xFA)


def background(slide, color=WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def shape(slide, kind, x, y, w, h, fill, line=None):
    item = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    item.fill.solid()
    item.fill.fore_color.rgb = fill
    item.line.color.rgb = line or fill
    item.line.width = Pt(1)
    return item


def text(slide, value, x, y, w, h, size=20, bold=False, color=INK,
         align=PP_ALIGN.LEFT, font="Calibri"):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    paragraph = frame.paragraphs[0]
    paragraph.text = value
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    paragraph.font.name = font
    paragraph.alignment = align
    paragraph.line_spacing = 1.08
    return box


def bullets(slide, items, x, y, w, h, size=20, color=INK, spacing=10):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = f"•  {item}"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = color
        paragraph.font.name = "Calibri"
        paragraph.line_spacing = 1.12
        paragraph.space_after = Pt(spacing)
    return box


def header(slide, kicker, title, subtitle=None):
    background(slide)
    shape(slide, MSO_SHAPE.RECTANGLE, 0, 0, 13.333, 0.16, AMBER)
    text(slide, kicker.upper(), 0.65, 0.38, 8.5, 0.32, 12, True, BLUE)
    text(slide, title, 0.65, 0.72, 12.0, 0.72, 34, True, NAVY)
    if subtitle:
        text(slide, subtitle, 0.65, 1.42, 12.0, 0.45, 17, False, MUTED)


def notes(slide, value):
    slide.notes_slide.placeholders[1].text = value


def card(slide, x, y, w, h, title, body, fill=LIGHT, accent=AMBER, title_size=19, body_size=16):
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill, LINE)
    shape(slide, MSO_SHAPE.RECTANGLE, x, y, 0.09, h, accent)
    text(slide, title, x + 0.28, y + 0.22, w - 0.5, 0.42, title_size, True, NAVY)
    text(slide, body, x + 0.28, y + 0.72, w - 0.5, h - 0.9, body_size, False, MUTED)


def metric_card(slide, x, y, w, value, label, fill=SKY, color=NAVY):
    shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, 1.25, fill, LINE)
    text(slide, value, x + 0.18, y + 0.16, w - 0.36, 0.52, 28, True, color, PP_ALIGN.CENTER)
    text(slide, label, x + 0.18, y + 0.76, w - 0.36, 0.34, 13, True, MUTED, PP_ALIGN.CENTER)


def screenshot_collage(slide, files_labels, y=1.95):
    # Three readable screenshots across the slide, each with a label above it.
    x_positions = [0.55, 4.72, 8.89]
    for x, (filename, label) in zip(x_positions, files_labels):
        text(slide, label, x, y, 3.9, 0.34, 15, True, NAVY, PP_ALIGN.CENTER)
        slide.shapes.add_picture(str(SCREENSHOTS / filename), Inches(x), Inches(y + 0.42),
                                 width=Inches(3.9), height=Inches(2.93))
        shape(slide, MSO_SHAPE.RECTANGLE, x, y + 0.42, 3.9, 0.05, AMBER)


def build(presenter: str | None = None) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    m = METRICS["metrics"]
    cm = m["confusion_matrix"]

    # 1 Title
    slide = prs.slides.add_slide(blank)
    background(slide, NAVY)
    shape(slide, MSO_SHAPE.RECTANGLE, 0, 7.18, 13.333, 0.32, AMBER)
    text(slide, "NATURAL LANGUAGE PROCESSING · FINAL PROJECT", 0.75, 0.65, 8.5, 0.4, 14, True, AMBER)
    text(slide, "Spam vs. Ham\nEmail Classifier", 0.75, 1.25, 8.2, 2.0, 52, True, WHITE)
    text(slide, "Machine learning that learns word patterns from labelled emails and predicts whether a new message is unwanted spam or legitimate ham.",
         0.75, 3.55, 7.9, 1.05, 21, False, RGBColor(0xD7, 0xE3, 0xF2))
    text(slide, presenter or "NLP Final Project", 0.75, 5.15, 7.5, 0.5, 20, True, WHITE)
    text(slide, "Offline demo · File upload · Live inbox simulation", 0.75, 5.72, 7.5, 0.4, 16, False, RGBColor(0xC8, 0xD7, 0xEA))
    metric_card(slide, 9.35, 1.25, 3.15, "95.00%", "held-out accuracy", WHITE, NAVY)
    metric_card(slide, 9.35, 2.85, 3.15, "160", "demonstration messages", WHITE, NAVY)
    metric_card(slide, 9.35, 4.45, 3.15, "120 / 40", "train / test split", WHITE, NAVY)
    notes(slide, "Introduce the project: a machine-learning classifier that separates unwanted spam from legitimate ham, with paste input, email-file upload and a live inbox simulation.")

    # 2 Introduction/problem
    slide = prs.slides.add_slide(blank)
    header(slide, "Introduction", "The problem: useful email mixed with spam",
           "Manual checking is slow, and suspicious messages can create real security risk.")
    card(slide, 0.65, 2.15, 3.9, 3.7, "Spam", "Fake prizes, account warnings, investment scams, free offers and requests for passwords or bank details.", RED_BG, RED)
    card(slide, 4.72, 2.15, 3.9, 3.7, "Ham", "Legitimate university notices, meetings, assignments, library messages and ordinary personal or workplace email.", GREEN_BG, GREEN)
    card(slide, 8.79, 2.15, 3.9, 3.7, "Need", "An automatic NLP classifier that learns patterns from labelled examples and explains its prediction with probabilities and indicative words.", SKY, BLUE)
    notes(slide, "Explain spam and ham with examples. The goal is not only a label; the system should show probability and evidence.")

    # 3 Objectives/features
    slide = prs.slides.add_slide(blank)
    header(slide, "Objectives", "What the system does")
    bullets(slide, [
        "Classify pasted email text as Spam or Ham",
        "Upload or drag and drop .txt / .eml email files up to 1 MB",
        "Extract sender, subject and readable body; strip HTML safely",
        "Show spam/ham probabilities and top indicative words and phrases",
        "Demonstrate automatic checking with a live inbox simulation",
        "Evaluate honestly on held-out test messages",
    ], 0.8, 1.95, 7.4, 4.7, 21)
    card(slide, 8.65, 1.95, 4.0, 4.55, "Classroom-safe", "The core demo is one offline HTML file. No internet, account, API key or external dataset download is required.\n\nReal Gmail connection is future work, not part of the current demo.", AMBER_BG, AMBER, 21, 18)
    notes(slide, "Walk through the features. Emphasise that uploaded files are processed locally and the live inbox is a simulation.")

    # 4 Dataset
    slide = prs.slides.add_slide(blank)
    header(slide, "Dataset", "Built-in demonstration dataset",
           "Balanced, labelled and honestly described — not a large real-world corpus.")
    metric_card(slide, 0.75, 2.15, 2.75, "160", "total messages")
    metric_card(slide, 3.8, 2.15, 2.75, "80 / 80", "spam / ham", RED_BG, RED)
    metric_card(slide, 6.85, 2.15, 2.75, "120", "training messages", GREEN_BG, GREEN)
    metric_card(slide, 9.9, 2.15, 2.75, "40", "held-out test messages", AMBER_BG, NAVY)
    bullets(slide, [
        "Deterministic stratified split with seed 42",
        "Training: 60 spam + 60 ham · Test: 20 spam + 20 ham",
        "Spam patterns: prizes, claims, bank details, urgent account warnings",
        "Ham patterns: meetings, reports, library, assignments and appointments",
    ], 0.85, 3.95, 11.7, 2.5, 20)
    notes(slide, "State the honesty line clearly: metrics describe this included demonstration test set, not every real inbox.")

    # 5 Methodology
    slide = prs.slides.add_slide(blank)
    header(slide, "Methodology", "NLP classification pipeline")
    steps = [
        ("1", "Input", "Pasted text, uploaded .txt/.eml file, or simulated inbox email"),
        ("2", "Preprocess", "Lowercase, tokenise, remove punctuation and stop words"),
        ("3", "Features", "Word unigrams + adjacent bigrams with counts"),
        ("4", "Learn", "Multinomial Naive Bayes with Laplace smoothing"),
        ("5", "Predict", "Compare spam and ham probabilities; show evidence"),
    ]
    for i, (num, title, body) in enumerate(steps):
        x = 0.55 + i * 2.56
        shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, 2.25, 2.32, 3.55, LIGHT, LINE)
        shape(slide, MSO_SHAPE.OVAL, x + 0.82, 2.5, 0.68, 0.68, NAVY2)
        text(slide, num, x + 0.82, 2.62, 0.68, 0.4, 20, True, AMBER, PP_ALIGN.CENTER)
        text(slide, title, x + 0.18, 3.42, 1.96, 0.42, 19, True, NAVY, PP_ALIGN.CENTER)
        text(slide, body, x + 0.2, 3.98, 1.92, 1.45, 15, False, MUTED, PP_ALIGN.CENTER)
        if i < 4:
            text(slide, "›", x + 2.3, 3.72, 0.32, 0.45, 30, True, AMBER, PP_ALIGN.CENTER)
    text(slide, "1,165 learned word and bigram features", 0.65, 6.25, 12.0, 0.45, 20, True, NAVY, PP_ALIGN.CENTER)
    notes(slide, "Explain each pipeline step simply. Bigrams such as 'free cash' and 'project report' preserve phrase meaning.")

    # 6 Algorithm
    slide = prs.slides.add_slide(blank)
    header(slide, "Algorithm", "Why Multinomial Naive Bayes?")
    bullets(slide, [
        "Designed for word-count features in text classification",
        "Fast to train and easy to explain in a viva",
        "Learns how often each word/phrase appears in spam vs. ham",
        "Laplace smoothing (alpha = 1.0) handles unseen words",
        "Log probabilities avoid numerical underflow",
        "Probability output supports an explainable decision",
    ], 0.8, 1.9, 7.35, 4.8, 20)
    card(slide, 8.55, 1.9, 4.1, 4.65, "Simple analogy",
         "A careful mail sorter remembers which words appear more often in the spam pile and which appear more often in the ham pile.\n\nFor a new email, it compares the total evidence and chooses the more likely pile.", SKY, BLUE, 21, 18)
    notes(slide, "Use the mail-sorter analogy first, then mention smoothing and log probabilities if asked.")

    # 7 Working collage 1
    slide = prs.slides.add_slide(blank)
    header(slide, "Methodology · Working demo", "Paste text: spam and ham results",
           "Real screenshots from the locally running app.")
    screenshot_collage(slide, [
        ("01-home-input.png", "Home / input"),
        ("02-spam-result.png", "Spam prediction"),
        ("03-ham-result.png", "Ham prediction"),
    ])
    text(slide, "Probability bars and indicative words explain why the model chose each class.",
         0.65, 5.75, 12.0, 0.55, 19, True, NAVY, PP_ALIGN.CENTER)
    notes(slide, "Point out the input, prediction, probability bars and indicative words in the spam and ham screenshots.")

    # 8 Working collage 2
    slide = prs.slides.add_slide(blank)
    header(slide, "Methodology · Working demo", "File upload, live inbox and evaluation",
           "The inbox is a labelled simulation, not a real Gmail connection.")
    screenshot_collage(slide, [
        ("04-file-upload-result.png", ".eml upload result"),
        ("05-live-inbox-simulation.png", "Live inbox simulation"),
        ("06-metrics-confusion-matrix.png", "Metrics + confusion matrix"),
    ])
    text(slide, "Upload parsing and automatic sample-email checking use the same trained model.",
         0.65, 5.75, 12.0, 0.55, 19, True, NAVY, PP_ALIGN.CENTER)
    notes(slide, "Explain upload parsing, then the simulation. Say clearly that real Gmail is future work.")

    # 9 Results
    slide = prs.slides.add_slide(blank)
    header(slide, "Results", "Held-out test performance",
           "Measured by running the included Python evaluation on 40 messages not used for training.")
    metric_card(slide, 0.75, 2.05, 2.75, f"{m['accuracy']*100:.2f}%", "accuracy")
    metric_card(slide, 3.8, 2.05, 2.75, f"{m['precision_spam']:.4f}", "precision (spam)", RED_BG, RED)
    metric_card(slide, 6.85, 2.05, 2.75, f"{m['recall_spam']:.4f}", "recall (spam)", GREEN_BG, GREEN)
    metric_card(slide, 9.9, 2.05, 2.75, f"{m['f1_spam']:.4f}", "F1 score", AMBER_BG, NAVY)
    # Confusion matrix as four labelled boxes
    labels = [
        (f"TN {cm['true_negative']}", "ham → ham", GREEN_BG, GREEN),
        (f"FP {cm['false_positive']}", "ham → spam", RED_BG, RED),
        (f"FN {cm['false_negative']}", "spam → ham", RED_BG, RED),
        (f"TP {cm['true_positive']}", "spam → spam", GREEN_BG, GREEN),
    ]
    for i, (value, label, fill, color) in enumerate(labels):
        x = 1.15 + i * 3.05
        shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, 3.85, 2.65, 1.45, fill, LINE)
        text(slide, value, x + 0.15, 4.05, 2.35, 0.52, 28, True, color, PP_ALIGN.CENTER)
        text(slide, label, x + 0.15, 4.72, 2.35, 0.35, 15, True, MUTED, PP_ALIGN.CENTER)
    text(slide, "38 of 40 test messages correct · all 20 spam detected · 2 ham false positives",
         0.65, 5.85, 12.0, 0.5, 20, True, NAVY, PP_ALIGN.CENTER)
    notes(slide, "Report only the measured metrics. Explain false positives and false negatives using the confusion matrix.")

    # 10 Limitations/future
    slide = prs.slides.add_slide(blank)
    header(slide, "Limitations & future work", "Honest limits and the Gmail next step")
    card(slide, 0.65, 1.95, 5.95, 4.75, "Limitations",
         "• Small English-only demonstration dataset\n• Text only: no sender reputation, links or attachments\n• New spam wording can avoid learned patterns\n• Legitimate payment/promotional words may cause false positives\n• Naive Bayes independence is a simplification", RED_BG, RED, 21, 17)
    card(slide, 6.75, 1.95, 5.95, 4.75, "Future work",
         "• Larger real dataset + TF-IDF / stronger models\n• Urdu and Roman Urdu support\n• Link, header and sender analysis\n• User feedback and false-positive cost analysis\n• Real Gmail API auto-checking: user signs in with their own Google account through OAuth; a running checker/backend monitors new mail and can apply labels", GREEN_BG, GREEN, 21, 17)
    notes(slide, "Be precise about Gmail: future work only. It needs the user's own OAuth sign-in, minimum permission and a running backend; secrets must not be committed.")

    # 11 Conclusion
    slide = prs.slides.add_slide(blank)
    background(slide, NAVY)
    shape(slide, MSO_SHAPE.RECTANGLE, 0, 0, 13.333, 0.16, AMBER)
    text(slide, "CONCLUSION", 0.75, 0.55, 6.0, 0.4, 14, True, AMBER)
    text(slide, "A complete, explainable\nNLP classifier", 0.75, 1.15, 8.3, 1.55, 44, True, WHITE)
    bullets(slide, [
        "Labelled data → preprocessing → word/bigram features",
        "Multinomial Naive Bayes probabilities with indicative evidence",
        "Paste, .txt/.eml upload and live inbox simulation",
        "95.00% accuracy on the included held-out test set",
        "Real Gmail auto-checking planned as future work",
    ], 0.85, 3.15, 8.1, 3.3, 20, WHITE, 8)
    card(slide, 9.35, 1.35, 3.2, 4.9, "Live demo order",
         "1. Spam sample\n2. Ham sample\n3. Sample .eml upload\n4. Start live inbox\n5. Metrics + matrix\n\nBackup: Run Full Demo", WHITE, AMBER, 20, 17)
    text(slide, "Thank you. Questions are welcome.", 0.75, 6.72, 8.0, 0.45, 20, True, AMBER)
    notes(slide, "Close with the pipeline, measured result and demo order. Thank the audience and invite questions.")

    output = PRESENTATION_DIR / "Spam-vs-Ham-Email-Classifier-Presentation.pptx"
    prs.save(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the Spam vs. Ham presentation.")
    parser.add_argument("--presenter", default=None, help="Optional presenter name for the title slide")
    args = parser.parse_args()
    print(build(args.presenter))
