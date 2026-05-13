"""Tests for the text chunker."""

from quikqwen.chunker import Chunk, chunk_text


def test_short_text_single_chunk():
    text = "Hello, this is a short sentence."
    chunks = chunk_text(text, max_len=250)
    assert len(chunks) == 1
    assert chunks[0].text == "Hello, this is a short sentence."
    assert chunks[0].paragraph_index == 0
    assert chunks[0].is_paragraph_end is True


def test_multiple_paragraphs():
    text = "First paragraph here.\n\nSecond paragraph here."
    chunks = chunk_text(text, max_len=250)
    assert len(chunks) == 2
    assert chunks[0].paragraph_index == 0
    assert chunks[1].paragraph_index == 1
    assert chunks[0].is_paragraph_end is True
    assert chunks[1].is_paragraph_end is True


def test_respects_max_len():
    text = "This is sentence one. This is sentence two. This is sentence three. This is sentence four."
    chunks = chunk_text(text, max_len=50)
    for chunk in chunks:
        assert len(chunk.text) <= 50, f"Chunk too long: {chunk.text!r} ({len(chunk.text)} chars)"


def test_long_sentence_split():
    long_sentence = "word " * 100  # ~500 chars
    chunks = chunk_text(long_sentence.strip(), max_len=100)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 100


def test_empty_text():
    chunks = chunk_text("", max_len=250)
    assert chunks == []


def test_preserves_paragraph_boundaries():
    text = "Sentence A. Sentence B.\n\nSentence C. Sentence D.\n\nSentence E."
    chunks = chunk_text(text, max_len=250)
    para_indices = [c.paragraph_index for c in chunks]
    assert 0 in para_indices
    assert 1 in para_indices
    assert 2 in para_indices


def test_clause_splitting():
    text = "This is the first clause; this is the second clause; this is the third clause; and this is the final clause of this very long sentence that exceeds the limit."
    chunks = chunk_text(text, max_len=80)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 80
