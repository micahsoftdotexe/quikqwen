"""Tests for ebook parsers."""

import tempfile
import zipfile
from pathlib import Path

from quikqwen.parsers.epub import EpubParser
from quikqwen.parsers.txt import TxtParser


CONTAINER_XML = b"""<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""


def _xhtml(body: str, *, title: str | None = None) -> bytes:
    heading = f"<h1>{title}</h1>" if title else ""
    return (
        "<?xml version='1.0' encoding='utf-8'?>"
        "<html xmlns='http://www.w3.org/1999/xhtml'><head><title>x</title></head>"
        f"<body>{heading}{body}</body></html>"
    ).encode("utf-8")


def _opf(spine_docs: list[dict], *, with_ncx: bool, nav_id: str | None) -> bytes:
    """Build a minimal OPF. spine_docs: [{id, href}, ...]."""
    manifest_items = "".join(
        f'<item id="{d["id"]}" href="{d["href"]}" media-type="application/xhtml+xml"/>'
        for d in spine_docs
    )
    if with_ncx:
        manifest_items += (
            '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
        )
    if nav_id:
        manifest_items += (
            f'<item id="{nav_id}" href="nav.xhtml" '
            'media-type="application/xhtml+xml" properties="nav"/>'
        )
    spine_attr = ' toc="ncx"' if with_ncx else ""
    spine_refs = "".join(f'<itemref idref="{d["id"]}"/>' for d in spine_docs)
    return (
        "<?xml version='1.0' encoding='utf-8'?>"
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="uid">test</dc:identifier>'
        "<dc:title>Test Book</dc:title>"
        "<dc:language>en</dc:language>"
        "</metadata>"
        f"<manifest>{manifest_items}</manifest>"
        f"<spine{spine_attr}>{spine_refs}</spine>"
        "</package>"
    ).encode("utf-8")


def _ncx(entries: list[tuple[str, str]]) -> bytes:
    """entries: [(label, src), ...]"""
    points = "".join(
        f'<navPoint id="np{i}" playOrder="{i + 1}">'
        f"<navLabel><text>{label}</text></navLabel>"
        f'<content src="{src}"/>'
        "</navPoint>"
        for i, (label, src) in enumerate(entries)
    )
    return (
        "<?xml version='1.0' encoding='utf-8'?>"
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
        "<head/><docTitle><text>Test</text></docTitle>"
        f"<navMap>{points}</navMap>"
        "</ncx>"
    ).encode("utf-8")


def _nav_doc(entries: list[tuple[str, str]]) -> bytes:
    """entries: [(label, href), ...]"""
    lis = "".join(f'<li><a href="{href}">{label}</a></li>' for label, href in entries)
    return (
        "<?xml version='1.0' encoding='utf-8'?>"
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
        "<head><title>nav</title></head><body>"
        f'<nav epub:type="toc"><ol>{lis}</ol></nav>'
        "</body></html>"
    ).encode("utf-8")


def _make_epub(
    path: Path,
    *,
    spine_docs: list[dict],
    ncx_entries: list[tuple[str, str]] | None = None,
    nav_entries: list[tuple[str, str]] | None = None,
) -> None:
    """Build a minimal valid EPUB at `path`.

    spine_docs: [{id, href, body, title?}, ...]. `href` is relative to OEBPS/.
    """
    nav_id = "navdoc" if nav_entries is not None else None
    with zipfile.ZipFile(path, "w") as zf:
        # mimetype must be the first entry and stored uncompressed
        zinfo = zipfile.ZipInfo("mimetype")
        zinfo.compress_type = zipfile.ZIP_STORED
        zf.writestr(zinfo, "application/epub+zip")
        zf.writestr("META-INF/container.xml", CONTAINER_XML)
        zf.writestr(
            "OEBPS/content.opf",
            _opf(spine_docs, with_ncx=ncx_entries is not None, nav_id=nav_id),
        )
        if ncx_entries is not None:
            zf.writestr("OEBPS/toc.ncx", _ncx(ncx_entries))
        if nav_entries is not None:
            zf.writestr("OEBPS/nav.xhtml", _nav_doc(nav_entries))
        for d in spine_docs:
            zf.writestr(
                f"OEBPS/{d['href']}",
                _xhtml(d["body"], title=d.get("title")),
            )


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


def _body(text: str) -> str:
    """Wrap a sentence into a single <p> long enough to clear the 50-char filter."""
    return f"<p>{text}</p>"


def test_epub_basic_spine_order():
    """No NCX, no nav doc, no h1 — verify spine order and "Chapter N" fallback."""
    docs = [
        {"id": "c1", "href": "c1.xhtml", "body": _body("First chapter paragraph with enough content to clear the filter.")},
        {"id": "c2", "href": "c2.xhtml", "body": _body("Second chapter paragraph with enough content to clear the filter.")},
        {"id": "c3", "href": "c3.xhtml", "body": _body("Third chapter paragraph with enough content to clear the filter.")},
    ]
    with tempfile.NamedTemporaryFile(suffix=".epub", delete=False) as f:
        _make_epub(Path(f.name), spine_docs=docs)
        chapters = EpubParser().parse(f.name)

    assert len(chapters) == 3
    assert [ch.title for ch in chapters] == ["Chapter 1", "Chapter 2", "Chapter 3"]
    assert "First chapter" in chapters[0].text
    assert "Second chapter" in chapters[1].text
    assert "Third chapter" in chapters[2].text
    Path(f.name).unlink()


def test_epub_titles_from_ncx():
    """NCX navPoint titles override the "Chapter N" fallback when no h1 is present."""
    docs = [
        {"id": "c1", "href": "c1.xhtml", "body": _body("Content of the prologue section here, plenty long.")},
        {"id": "c2", "href": "c2.xhtml", "body": _body("Content of the epilogue section here, plenty long.")},
    ]
    ncx = [("Prologue", "c1.xhtml"), ("Epilogue", "c2.xhtml")]
    with tempfile.NamedTemporaryFile(suffix=".epub", delete=False) as f:
        _make_epub(Path(f.name), spine_docs=docs, ncx_entries=ncx)
        chapters = EpubParser().parse(f.name)

    assert [ch.title for ch in chapters] == ["Prologue", "Epilogue"]
    Path(f.name).unlink()


def test_epub_titles_from_nav_doc():
    """EPUB 3 nav doc supplies titles when no NCX is present."""
    docs = [
        {"id": "c1", "href": "c1.xhtml", "body": _body("Body content of the opening chapter, long enough to keep.")},
        {"id": "c2", "href": "c2.xhtml", "body": _body("Body content of the closing chapter, long enough to keep.")},
    ]
    nav = [("Opening", "c1.xhtml"), ("Closing", "c2.xhtml")]
    with tempfile.NamedTemporaryFile(suffix=".epub", delete=False) as f:
        _make_epub(Path(f.name), spine_docs=docs, nav_entries=nav)
        chapters = EpubParser().parse(f.name)

    assert [ch.title for ch in chapters] == ["Opening", "Closing"]
    Path(f.name).unlink()


def test_epub_skips_short_documents():
    """Documents with under 50 chars of paragraph text are dropped (cover/copyright pages)."""
    docs = [
        {"id": "cover", "href": "cover.xhtml", "body": _body("Cover.")},  # too short
        {"id": "c1", "href": "c1.xhtml", "body": _body("Real chapter content with plenty of words to keep.")},
        {"id": "c2", "href": "c2.xhtml", "body": _body("Another real chapter with plenty of words to keep.")},
    ]
    with tempfile.NamedTemporaryFile(suffix=".epub", delete=False) as f:
        _make_epub(Path(f.name), spine_docs=docs)
        chapters = EpubParser().parse(f.name)

    assert len(chapters) == 2
    assert all("Real" in ch.text or "Another" in ch.text for ch in chapters)
    Path(f.name).unlink()
