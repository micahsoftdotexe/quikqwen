"""Sentence-aware text chunking for Qwen 3 TTS."""

from dataclasses import dataclass

import pysbd


DEFAULT_MAX_CHUNK_LEN = 250

# Clause boundary characters for splitting long sentences
CLAUSE_SEPARATORS = ["; ", ", ", " - ", " -- "]


@dataclass
class Chunk:
    """A text chunk ready for synthesis."""

    text: str
    paragraph_index: int  # which paragraph this chunk belongs to
    is_paragraph_end: bool  # True if this is the last chunk of a paragraph


def chunk_text(text: str, max_len: int = DEFAULT_MAX_CHUNK_LEN, language: str = "en") -> list[Chunk]:
    """Split text into chunks suitable for Qwen 3 TTS inference.

    Splits by paragraphs, then by sentences, accumulating sentences up to
    max_len characters. Long sentences are split at clause boundaries.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    segmenter = pysbd.Segmenter(language=language, clean=False)
    chunks = []

    for para_idx, paragraph in enumerate(paragraphs):
        sentences = segmenter.segment(paragraph)
        para_chunks = _chunk_sentences(sentences, max_len)

        for i, chunk_text_str in enumerate(para_chunks):
            is_last = i == len(para_chunks) - 1
            chunks.append(Chunk(
                text=chunk_text_str,
                paragraph_index=para_idx,
                is_paragraph_end=is_last,
            ))

    return chunks


def _chunk_sentences(sentences: list[str], max_len: int) -> list[str]:
    """Accumulate sentences into chunks up to max_len characters."""
    chunks = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_len:
            # Flush current buffer
            if current:
                chunks.append(current.strip())
                current = ""
            # Split the long sentence
            chunks.extend(_split_long_sentence(sentence, max_len))
        elif len(current) + len(sentence) + 1 <= max_len:
            current = f"{current} {sentence}" if current else sentence
        else:
            chunks.append(current.strip())
            current = sentence

    if current:
        chunks.append(current.strip())

    return chunks


def _split_long_sentence(sentence: str, max_len: int) -> list[str]:
    """Split a sentence that exceeds max_len at clause boundaries, then word boundaries."""
    # Try clause separators first
    for sep in CLAUSE_SEPARATORS:
        if sep in sentence:
            parts = sentence.split(sep)
            result = _chunk_sentences(
                [p + ("," if sep == ", " else "") for p in parts if p.strip()],
                max_len,
            )
            if all(len(c) <= max_len for c in result):
                return result

    # Fall back to word-level splitting
    words = sentence.split()
    chunks = []
    current = ""

    for word in words:
        if len(current) + len(word) + 1 <= max_len:
            current = f"{current} {word}" if current else word
        else:
            if current:
                chunks.append(current.strip())
            current = word

    if current:
        chunks.append(current.strip())

    return chunks
