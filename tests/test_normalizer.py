"""Tests for the text normalizer."""

from quikqwen.normalizer import normalize_text


def test_smart_quotes():
    text = "“Hello,” she said. ‘Goodbye.’"
    result = normalize_text(text)
    assert "“" not in result
    assert "”" not in result
    assert '"Hello,"' in result


def test_em_dash():
    text = "word—another word"
    result = normalize_text(text)
    assert "—" not in result


def test_abbreviations():
    text = "Dr. Smith met Mr. Jones and Mrs. Brown."
    result = normalize_text(text)
    assert "Doctor Smith" in result
    assert "Mister Jones" in result
    assert "Missus Brown" in result


def test_footnote_markers():
    text = "This is a fact [1] and another [23] here."
    result = normalize_text(text)
    assert "[1]" not in result
    assert "[23]" not in result


def test_urls_removed():
    text = "Visit https://example.com/page for more info."
    result = normalize_text(text)
    assert "https://example.com" not in result


def test_email_removed():
    text = "Contact user@example.com for help."
    result = normalize_text(text)
    assert "user@example.com" not in result


def test_whitespace_collapse():
    text = "Too   many    spaces   here."
    result = normalize_text(text)
    assert "  " not in result


def test_paragraph_preservation():
    text = "Paragraph one.\n\nParagraph two."
    result = normalize_text(text)
    assert "\n\n" in result


def test_empty_text():
    assert normalize_text("") == ""
