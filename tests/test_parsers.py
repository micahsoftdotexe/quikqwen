"""Tests for ebook parsers."""

import tempfile
from pathlib import Path

from quikqwen.parsers.txt import TxtParser


def test_txt_no_chapters():
    """Plain text without chapter headings is treated as one chapter."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("This is some plain text without any chapter headings.\n\n")
        f.write("It has multiple paragraphs but no structure.\n\n")
        f.write("Just flowing text content here.")
        f.flush()

        parser = TxtParser()
        chapters = parser.parse(f.name)

    assert len(chapters) == 1
    assert chapters[0].title == "Full Text"
    assert "plain text" in chapters[0].text
    Path(f.name).unlink()


def test_txt_with_chapters():
    """Text with chapter headings is split correctly."""
    content = (
        "Chapter 1: The Beginning\n\n"
        "First chapter content here. It has some text.\n\n"
        "More text in the first chapter.\n\n"
        "Chapter 2: The Middle\n\n"
        "Second chapter content here.\n\n"
        "Chapter 3: The End\n\n"
        "Third chapter content."
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(content)
        f.flush()

        parser = TxtParser()
        chapters = parser.parse(f.name)

    assert len(chapters) == 3
    assert chapters[0].title == "Chapter 1: The Beginning"
    assert "First chapter content" in chapters[0].text
    assert chapters[1].title == "Chapter 2: The Middle"
    assert chapters[2].title == "Chapter 3: The End"
    Path(f.name).unlink()


def test_txt_empty_chapters_filtered():
    """Chapters with no content are filtered out."""
    content = (
        "Chapter 1\n\n"
        "Has content.\n\n"
        "Chapter 2\n\n"
        "Chapter 3\n\n"
        "Also has content."
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(content)
        f.flush()

        parser = TxtParser()
        chapters = parser.parse(f.name)

    titles = [ch.title for ch in chapters]
    assert "Chapter 1" in titles
    assert "Chapter 3" in titles
    assert len(chapters) == 2
    Path(f.name).unlink()
