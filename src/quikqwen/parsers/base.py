"""Base parser interface and Chapter dataclass."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Chapter:
    """A single chapter extracted from an ebook."""

    title: str
    index: int
    text: str  # Clean plain text, paragraphs separated by \n\n


class EbookParser(ABC):
    """Abstract base class for ebook parsers."""

    @abstractmethod
    def parse(self, file_path: str) -> list[Chapter]:
        """Parse an ebook file and return an ordered list of chapters."""
        ...
