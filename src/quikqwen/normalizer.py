"""Text normalization for TTS-friendly output."""

import re
import unicodedata


# Bumped whenever normalization behavior changes; the resume manifest stores
# this and invalidates cached WAVs when it differs.
NORMALIZER_VERSION = 1


# Smart quotes and typographic characters
CHAR_REPLACEMENTS = {
    "‘": "'",   # left single quote
    "’": "'",   # right single quote
    "“": '"',   # left double quote
    "”": '"',   # right double quote
    "–": ", ",  # en dash
    "—": ", ",  # em dash
    "…": "...", # ellipsis
    " ": " ",   # non-breaking space
}

# Common abbreviations to expand
ABBREVIATIONS = {
    r"\bDr\.": "Doctor",
    r"\bMr\.": "Mister",
    r"\bMrs\.": "Missus",
    r"\bMs\.": "Miss",
    r"\bProf\.": "Professor",
    r"\bSt\.": "Saint",
    r"\bGen\.": "General",
    r"\bSgt\.": "Sergeant",
    r"\bCpl\.": "Corporal",
    r"\bLt\.": "Lieutenant",
    r"\bCapt\.": "Captain",
    r"\bCol\.": "Colonel",
    r"\bvs\.": "versus",
    r"\betc\.": "etcetera",
    r"\bJr\.": "Junior",
    r"\bSr\.": "Senior",
    r"\bInc\.": "Incorporated",
    r"\bCorp\.": "Corporation",
}

# Patterns to remove
REMOVE_PATTERNS = [
    re.compile(r"\[\d+\]"),                    # footnote markers [1], [23]
    re.compile(r"\{[^}]*\}"),                  # curly brace content
    re.compile(r"https?://\S+"),               # URLs
    re.compile(r"\S+@\S+\.\S+"),               # email addresses
    re.compile(r"[*_]{1,3}"),                   # markdown emphasis markers
]


def normalize_text(text: str) -> str:
    """Clean and normalize text for TTS synthesis."""
    # Replace typographic characters
    for char, replacement in CHAR_REPLACEMENTS.items():
        text = text.replace(char, replacement)

    # Normalize unicode (decompose then recompose)
    text = unicodedata.normalize("NFC", text)

    # Remove unwanted patterns
    for pattern in REMOVE_PATTERNS:
        text = pattern.sub("", text)

    # Expand abbreviations
    for pattern, expansion in ABBREVIATIONS.items():
        text = re.sub(pattern, expansion, text)

    # Normalize whitespace within lines (preserve paragraph breaks)
    lines = text.split("\n\n")
    lines = [" ".join(line.split()) for line in lines]
    text = "\n\n".join(line for line in lines if line)

    # Strip stray spaces before sentence punctuation — produced when the
    # parser splits on inline tags whose contents end in punctuation
    # (e.g. "<em>foo,</em> bar" → "foo , bar" → "foo, bar").
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)

    return text.strip()
