"""EPUB parser using ebooklib and BeautifulSoup."""

import warnings

import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from quikqwen.parsers.base import Chapter, EbookParser

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


class EpubParser(EbookParser):

    def parse(self, file_path: str) -> list[Chapter]:
        book = epub.read_epub(file_path, options={"ignore_ncx": False})

        toc_titles = self._extract_toc_titles(book)
        chapters = []
        chapter_index = 0

        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            text = self._extract_text(item.get_content())
            if not text or len(text.strip()) < 50:
                continue

            title = self._extract_title(item.get_content())
            if not title:
                item_id = item.get_id()
                title = toc_titles.get(item_id, f"Chapter {chapter_index + 1}")

            chapter_index += 1
            chapters.append(Chapter(title=title, index=chapter_index, text=text))

        return chapters

    def _extract_toc_titles(self, book: epub.EpubBook) -> dict[str, str]:
        """Build a mapping of item hrefs/ids to TOC titles."""
        titles = {}
        for toc_entry in book.toc:
            if isinstance(toc_entry, epub.Link):
                href = toc_entry.href.split("#")[0]
                titles[href] = toc_entry.title
            elif isinstance(toc_entry, tuple) and len(toc_entry) == 2:
                section, children = toc_entry
                if isinstance(section, epub.Link):
                    href = section.href.split("#")[0]
                    titles[href] = section.title
        return titles

    def _extract_title(self, html_content: bytes) -> str | None:
        """Try to extract a chapter title from h1/h2 tags."""
        soup = BeautifulSoup(html_content, "lxml")
        for tag in ("h1", "h2", "h3"):
            heading = soup.find(tag)
            if heading:
                title = heading.get_text(separator=" ", strip=True)
                if title:
                    return title
        return None

    def _extract_text(self, html_content: bytes) -> str:
        """Extract clean paragraph text from HTML content."""
        soup = BeautifulSoup(html_content, "lxml")

        # Remove script, style, and nav elements
        for element in soup.find_all(["script", "style", "nav"]):
            element.decompose()

        paragraphs = []
        for p in soup.find_all("p"):
            # separator=" " prevents inline tags (<em>, <span>, etc.) from
            # mashing adjacent words together — "the<span>Quetzel</span>" was
            # producing "theQuetzel". normalize_text collapses any resulting
            # double-spaces downstream.
            text = p.get_text(separator=" ", strip=True)
            if text:
                paragraphs.append(text)

        return "\n\n".join(paragraphs)
