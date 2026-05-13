"""Plain text parser."""

import re

from quikqwen.parsers.base import Chapter, EbookParser

# Matches lines like "Chapter 1", "CHAPTER ONE", "Chapter I: The Beginning"
CHAPTER_PATTERN = re.compile(
    r"^(?:chapter|part)\s+[\dIVXLCivxlc]+[.:)}\-]?[^\S\n]*[^\n]*$",
    re.IGNORECASE | re.MULTILINE,
)


class TxtParser(EbookParser):

    def parse(self, file_path: str) -> list[Chapter]:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        splits = list(CHAPTER_PATTERN.finditer(content))

        if not splits:
            # No chapter headings found — treat whole file as one chapter
            return [Chapter(title="Full Text", index=1, text=content.strip())]

        chapters = []
        for i, match in enumerate(splits):
            title = match.group(0).strip()
            start = match.end()
            end = splits[i + 1].start() if i + 1 < len(splits) else len(content)
            text = content[start:end].strip()

            if text:
                chapters.append(Chapter(title=title, index=i + 1, text=text))

        return chapters
