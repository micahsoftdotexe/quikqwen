"""EPUB parser using stdlib zipfile + lxml + BeautifulSoup.

Parses EPUB 2 and EPUB 3 archives without depending on the AGPL-licensed
``ebooklib``. Iterates documents in spine order — the publisher's intended
reading order — and pulls chapter titles from the NCX (EPUB 2) or nav doc
(EPUB 3), falling back to in-document h1/h2/h3 headings.
"""

import posixpath
import warnings
import zipfile
from urllib.parse import unquote

from lxml import etree
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from quikqwen.parsers.base import Chapter, EbookParser

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

XHTML_MEDIA_TYPE = "application/xhtml+xml"
MIN_CHAPTER_CHARS = 50


class EpubParser(EbookParser):

    def parse(self, file_path: str) -> list[Chapter]:
        with zipfile.ZipFile(file_path) as zf:
            if "META-INF/encryption.xml" in zf.namelist():
                raise ValueError(
                    "Encrypted EPUB not supported (META-INF/encryption.xml present)."
                )

            opf_path = self._find_opf_path(zf)
            opf_root = etree.fromstring(zf.read(opf_path))
            opf_dir = posixpath.dirname(opf_path)

            manifest = self._parse_manifest(opf_root, opf_dir)
            spine_ids = self._parse_spine(opf_root)
            toc_titles = self._parse_toc(opf_root, manifest, opf_dir, zf)

            chapters: list[Chapter] = []
            chapter_index = 0

            for idref in spine_ids:
                item = manifest.get(idref)
                if item is None:
                    continue
                href, media_type, _props = item
                if media_type != XHTML_MEDIA_TYPE:
                    continue
                try:
                    content = zf.read(href)
                except KeyError:
                    continue

                text = self._extract_text(content)
                if not text or len(text.strip()) < MIN_CHAPTER_CHARS:
                    continue

                title = self._extract_title(content)
                if not title:
                    title = toc_titles.get(href) or f"Chapter {chapter_index + 1}"

                chapter_index += 1
                chapters.append(Chapter(title=title, index=chapter_index, text=text))

            return chapters

    @staticmethod
    def _find_opf_path(zf: zipfile.ZipFile) -> str:
        container = etree.fromstring(zf.read("META-INF/container.xml"))
        rootfiles = container.xpath(".//*[local-name()='rootfile']")
        if not rootfiles:
            raise ValueError("Invalid EPUB: no <rootfile> in META-INF/container.xml")
        full_path = rootfiles[0].get("full-path")
        if not full_path:
            raise ValueError("Invalid EPUB: <rootfile> missing full-path attribute")
        return unquote(full_path)

    @staticmethod
    def _resolve_href(href: str, opf_dir: str) -> str:
        href = unquote(href).split("#", 1)[0]
        return posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else href

    def _parse_manifest(
        self, opf_root: etree._Element, opf_dir: str
    ) -> dict[str, tuple[str, str | None, str]]:
        manifest: dict[str, tuple[str, str | None, str]] = {}
        for item in opf_root.xpath(".//*[local-name()='item']"):
            item_id = item.get("id")
            href = item.get("href")
            if not item_id or not href:
                continue
            resolved = self._resolve_href(href, opf_dir)
            manifest[item_id] = (
                resolved,
                item.get("media-type"),
                item.get("properties", ""),
            )
        return manifest

    @staticmethod
    def _parse_spine(opf_root: etree._Element) -> list[str]:
        ids: list[str] = []
        for itemref in opf_root.xpath(".//*[local-name()='itemref']"):
            idref = itemref.get("idref")
            if idref:
                ids.append(idref)
        return ids

    def _parse_toc(
        self,
        opf_root: etree._Element,
        manifest: dict[str, tuple[str, str | None, str]],
        opf_dir: str,
        zf: zipfile.ZipFile,
    ) -> dict[str, str]:
        """Return {resolved_href: title} from NCX and/or EPUB 3 nav doc."""
        titles: dict[str, str] = {}

        # EPUB 3 nav doc — fill first so NCX entries can override.
        nav_id = None
        for item_id, (_href, _media, props) in manifest.items():
            if props and "nav" in props.split():
                nav_id = item_id
                break
        if nav_id is not None:
            nav_href = manifest[nav_id][0]
            try:
                nav_bytes = zf.read(nav_href)
                titles.update(self._parse_nav_doc(nav_bytes, nav_href))
            except (KeyError, ValueError):
                pass

        # NCX (EPUB 2; most EPUB 3 books ship one for compat).
        spine_els = opf_root.xpath(".//*[local-name()='spine']")
        ncx_id = spine_els[0].get("toc") if spine_els else None
        if ncx_id and ncx_id in manifest:
            ncx_href = manifest[ncx_id][0]
            try:
                ncx_root = etree.fromstring(zf.read(ncx_href))
                titles.update(self._parse_ncx(ncx_root, opf_dir))
            except (KeyError, etree.XMLSyntaxError):
                pass

        return titles

    @staticmethod
    def _parse_ncx(ncx_root: etree._Element, opf_dir: str) -> dict[str, str]:
        titles: dict[str, str] = {}
        for nav_point in ncx_root.xpath(".//*[local-name()='navPoint']"):
            text_el = nav_point.find(".//{*}text")
            content_el = nav_point.find(".//{*}content")
            if text_el is None or content_el is None:
                continue
            label = "".join(text_el.itertext()).strip()
            src = content_el.get("src")
            if not label or not src:
                continue
            href = EpubParser._resolve_href(src, opf_dir)
            titles.setdefault(href, label)  # first nav entry wins (top-level chapter)
        return titles

    def _parse_nav_doc(self, nav_bytes: bytes, nav_href: str) -> dict[str, str]:
        """Extract titles from an EPUB 3 nav doc. Hrefs in the nav doc are
        relative to the nav doc itself, not to the OPF."""
        soup = BeautifulSoup(nav_bytes, "lxml")
        nav_el = soup.find("nav", attrs={"epub:type": "toc"})
        if nav_el is None:
            nav_el = soup.find("nav", attrs={"role": "doc-toc"})
        if nav_el is None:
            nav_el = soup.find("nav")  # last-ditch: any nav
        if nav_el is None:
            return {}

        nav_dir = posixpath.dirname(nav_href)
        titles: dict[str, str] = {}
        for a in nav_el.find_all("a"):
            href = a.get("href")
            label = a.get_text(separator=" ", strip=True)
            if not href or not label:
                continue
            resolved = self._resolve_href(href, nav_dir)
            titles.setdefault(resolved, label)
        return titles

    @staticmethod
    def _extract_title(html_content: bytes) -> str | None:
        """Try to extract a chapter title from h1/h2/h3 tags."""
        soup = BeautifulSoup(html_content, "lxml")
        for tag in ("h1", "h2", "h3"):
            heading = soup.find(tag)
            if heading:
                title = heading.get_text(separator=" ", strip=True)
                if title:
                    return title
        return None

    @staticmethod
    def _extract_text(html_content: bytes) -> str:
        """Extract clean paragraph text from HTML content."""
        soup = BeautifulSoup(html_content, "lxml")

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
