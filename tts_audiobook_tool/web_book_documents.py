"""Read local book documents through the shared browser import flow."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from posixpath import normpath
import re
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

from bs4 import BeautifulSoup

from tts_audiobook_tool.app_support import app_text
from tts_audiobook_tool.app_types import Book, BookSegmentationSettings
from tts_audiobook_tool.constants import MAX_WORDS_PER_SEGMENT_DEFAULT
from tts_audiobook_tool.constants_config import PROJECT_DEFAULT_SEGMENTATION_STRATEGY
from tts_audiobook_tool.project_support.project_text_io_util import ProjectTextIOUtil
from tts_audiobook_tool.text_ops.epub_css import EpubStylesheets, extract_stylesheet_refs
from tts_audiobook_tool.text_ops.epub_extractor import (
    EpubChapterExtraction, EpubExtractor, EpubNavigationTarget, EpubSourceChapter, EpubTextChapter,
)
from tts_audiobook_tool.text_ops.epub_format_reapply import EpubFormatReapplyResult, reapply_chapter_formatting
from tts_audiobook_tool.text_ops.phrase_grouper import PhraseGrouper
from tts_audiobook_tool.text_ops.text_format import BOLD, ITALIC, UNDERLINE

if TYPE_CHECKING:
    from tts_audiobook_tool.web_backend import BookSession


_FORMATS = {
    ".epub": "epub", ".txt": "txt", ".md": "markdown", ".markdown": "markdown",
    ".html": "html", ".htm": "html", ".xhtml": "html", ".docx": "docx",
}
BOOK_DOCUMENT_SUFFIXES = tuple(_FORMATS)
MAX_BOOK_TEXT_LENGTH = 16 * 1024 * 1024
_MAX_DOCUMENT_SIZE = 32 * 1024 * 1024
_MAX_ARCHIVE_SIZE = 128 * 1024 * 1024
_MAX_ARCHIVE_ENTRIES = 10_000
_MAX_EPUB_EXPANDED_SIZE = 256 * 1024 * 1024
_SKIP_HTML = "script, style, template, link, meta, base, nav, footer, [hidden], [aria-hidden=true]"
_HEADING_TAGS = tuple(f"h{level}" for level in range(1, 7))
_HTML_HIDDEN = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\s*(?:!important)?\s*(?:;|$)", re.I)
_FRONT_MATTER_FIELD = re.compile(r"^[A-Za-z_][\w-]*:\s*")
_WORD_NAMESPACES = ("http://schemas.openxmlformats.org/wordprocessingml/2006/main", "http://purl.oclc.org/ooxml/wordprocessingml/main")
_WORD_OUTLINE_LEVELS = frozenset("012345678")


class BookDocumentError(ValueError):
    """A document error that can be shown in the browser."""


@dataclass(frozen=True)
class BookDocument:
    format: str
    title: str
    chapters: tuple[EpubTextChapter, ...]
    warnings: tuple[str, ...] = ()

    @property
    def source_kind(self) -> str:
        return "epub" if self.format == "epub" else "plain_text"

    @property
    def text(self) -> str:
        return "\n\n".join(chapter.text for chapter in self.chapters)


def book_document_format(path: str | Path) -> str:
    """Return the canonical parser for a supported document name."""
    format_name = _FORMATS.get(Path(path).suffix.lower())
    if format_name is None:
        raise BookDocumentError("Choose an EPUB, UTF-8 text, Markdown, HTML or Word document.")
    return format_name


def _document_path(path: str | Path | None, upload_root: str | Path | None) -> Path:
    if not path:
        raise BookDocumentError("Choose a book document to import.")
    source = Path(path)
    book_document_format(source)
    if upload_root is None:
        if not source.is_file():
            raise BookDocumentError("The book document could not be opened.")
        return source

    from tts_audiobook_tool.web_tools import WebToolsError, _uploaded_file

    try:
        return _uploaded_file(str(source), upload_root, BOOK_DOCUMENT_SUFFIXES)
    except WebToolsError as error:
        raise BookDocumentError("Choose a book document from the upload field.") from error


def _markdown_html(text: str) -> tuple[str, str]:
    # markdown-it-py is supplied by Rich, an application dependency.
    from markdown_it import MarkdownIt

    title = ""
    lines = text.splitlines(keepends=True)
    if lines and lines[0].strip() == "---":
        line_end = next((index for index, line in enumerate(lines[1:100], 1) if line.strip() in {"---", "..."}), None)
        if line_end is not None and any(_FRONT_MATTER_FIELD.match(line) for line in lines[1:line_end]):
            for line in lines[1:line_end]:
                key, _, value = line.partition(":")
                if key.strip().casefold() == "title":
                    title = value.strip().strip("\"'")
                    break
            text = "".join(lines[line_end + 1:])
    return MarkdownIt("commonmark").render(text), title


def _html_chapters(data: str | bytes, path: Path, title: str = "") -> tuple[str, tuple[EpubTextChapter, ...]]:
    # Parse from memory with the standard local parser. The stylesheet map is
    # empty so only inline CSS can affect formatting and no references are read.
    soup = BeautifulSoup(data, "html.parser")
    css = EpubStylesheets({}).resolver_for(extract_stylesheet_refs(str(soup), path.name))
    document_title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for tag in soup.select(_SKIP_HTML):
        if tag.name is not None:
            tag.decompose()
    for tag in soup.find_all(style=_HTML_HIDDEN):
        if tag.name is not None:
            tag.decompose()

    root = soup.body or soup
    headings = [tag for tag in root.find_all(_HEADING_TAGS) if tag.get_text(strip=True)]
    main_titles = [heading for heading in headings if heading.name == "h1"]
    if len(main_titles) == 1:
        title = title or document_title or main_titles[0].get_text(" ", strip=True)
        headings = [heading for heading in headings if heading.name != "h1"] or headings
    title = " ".join((title or document_title or path.stem).split())

    targets = []
    if headings:
        level = min(heading.name for heading in headings)
        used_ids = {tag.get("id") for tag in root.find_all(id=True)}
        for order, heading in enumerate(heading for heading in headings if heading.name == level):
            anchor = f"book-section-{order}"
            while anchor in used_ids:
                anchor += "-"
            used_ids.add(anchor)
            heading.insert_before(soup.new_tag("a", id=anchor))
            targets.append(EpubNavigationTarget(heading.get_text(" ", strip=True), path.name, anchor, f"{path.name}#{anchor}", order))

    extracted = EpubExtractor.DEFAULT_EXTRACTOR.extract_text(
        EpubSourceChapter("", path.name, "text/html", str(soup), targets, css),
    )
    return title, tuple(
        EpubTextChapter(piece.navigation_target.title if piece.navigation_target else "", path.name, piece.text, piece.styled)
        for piece in extracted.slices if app_text.is_vocalizable(piece.text)
    )


class _WordXmlTree(ET.TreeBuilder):
    def doctype(self, _name, _public_id, _system_id):
        raise BookDocumentError("The Word document contains an unsupported XML declaration.")


def _word_xml(archive: ZipFile, name: str, *, optional: bool = False) -> ET.Element | None:
    try:
        info = archive.getinfo(name)
    except KeyError:
        if optional:
            return None
        raise BookDocumentError("The Word document is missing its main document text.") from None
    if info.file_size > _MAX_DOCUMENT_SIZE:
        raise BookDocumentError("The Word document contains an oversized XML part.")
    with archive.open(info) as opened:
        return ET.parse(opened, parser=ET.XMLParser(target=_WordXmlTree())).getroot()


def _word_elements(node: ET.Element, tag: str, ignored: set[str]):
    if node.tag not in ignored:
        if node.tag == tag:
            yield node
        else:
            for child in node:
                yield from _word_elements(child, tag, ignored)


def _word_style(properties: ET.Element | None, ns: str, inherited: int = 0) -> int:
    if properties is not None:
        for tag, mask in (("b", BOLD), ("i", ITALIC), ("u", UNDERLINE)):
            item = properties.find(ns + tag)
            if item is not None:
                if item.get(ns + "val", "true").lower() in {"false", "0", "off", "none"}:
                    inherited &= ~mask
                else:
                    inherited |= mask
    return inherited


def _word_styles(styles: dict[str, ET.Element], ns: str, style: str):
    chain = []
    used = set()
    while style in styles and style not in used:
        used.add(style)
        properties = styles[style]
        chain.append(properties)
        parent = properties.find(ns + "basedOn")
        style = parent.get(ns + "val", "") if parent is not None else ""
    return reversed(chain)


def _word_run(run: ET.Element, ns: str, styles: dict[str, ET.Element], inherited: int) -> str:
    properties = run.find(ns + "rPr")
    if properties is not None:
        hide = properties.find(ns + "vanish")
        if hide is not None and hide.get(ns + "val", "true").lower() not in {"false", "0", "off"}:
            return ""
        style_ref = properties.find(ns + "rStyle")
        if style_ref is not None:
            for style in _word_styles(styles, ns, style_ref.get(ns + "val", "")):
                inherited = _word_style(style.find(ns + "rPr"), ns, inherited)
    mask = _word_style(properties, ns, inherited)
    parts = []
    for item in run:
        if item.tag == ns + "t":
            parts.append(escape(item.text or ""))
        elif item.tag in {ns + "tab", ns + "ptab"}:
            parts.append(" ")
        elif item.tag in {ns + "br", ns + "cr"}:
            parts.append("<br>")
        elif item.tag == ns + "noBreakHyphen":
            parts.append("\N{NON-BREAKING HYPHEN}")
    rendered = "".join(parts)
    for bit, tag in ((BOLD, "b"), (ITALIC, "i"), (UNDERLINE, "u")):
        if mask & bit and rendered:
            rendered = f"<{tag}>{rendered}</{tag}>"
    return rendered


def _word_paragraph(paragraph: ET.Element, ns: str, styles: dict[str, ET.Element], ignored: set[str]) -> str:
    style_ref = paragraph.find(f"{ns}pPr/{ns}pStyle")
    style_id = style_ref.get(ns + "val", "") if style_ref is not None else ""
    chain = list(_word_styles(styles, ns, style_id))
    label = chain[-1].find(ns + "name") if chain else None
    name = (label.get(ns + "val", "") if label is not None else style_id).strip().casefold().replace(" ", "")
    if name.startswith("toc"):
        return ""
    heading = re.fullmatch(r"heading([1-9])", name)
    level = int(heading[1]) if heading else (1 if name == "title" else 0)
    mask = 0
    for props in [*chain, paragraph]:
        outline = props.find(f"{ns}pPr/{ns}outlineLvl")
        if outline is not None and (value := outline.get(ns + "val")) in _WORD_OUTLINE_LEVELS:
            level = int(value) + 1
        mask = _word_style(props.find(ns + "rPr"), ns, mask)
    segments = [_word_run(run, ns, styles, mask) for run in _word_elements(paragraph, ns + "r", ignored)]
    tag = f"h{min(6, level)}" if level else "p"
    return f"<{tag}>{''.join(segments)}</{tag}>" if any(segments) else ""


def _word_html(path: Path) -> tuple[str, str]:
    with ZipFile(path) as archive:
        if len(archive.infolist()) > _MAX_ARCHIVE_ENTRIES:
            raise BookDocumentError("The Word document contains too many archive entries.")
        document = _word_xml(archive, "word/document.xml")
        style_root = _word_xml(archive, "word/styles.xml", optional=True)
        core = _word_xml(archive, "docProps/core.xml", optional=True)
    ns = next((f"{{{uri}}}" for uri in _WORD_NAMESPACES if document.tag == f"{{{uri}}}document"), "")
    body = document.find(ns + "body") if ns else None
    if body is None:
        raise BookDocumentError("The Word document has no readable main text.")
    title = core.findtext("{http://purl.org/dc/elements/1.1/}title", "") if core is not None else ""
    styles = {style.get(ns + "styleId", ""): style for style in style_root.findall(ns + "style")} if style_root is not None else {}
    ignored = {ns + tag for tag in ("del", "moveFrom", "drawing", "pict", "object", "txbxContent", "altChunk")}
    html = "".join(_word_paragraph(paragraph, ns, styles, ignored) for paragraph in _word_elements(body, ns + "p", ignored))
    return html, title.strip()


def _epub_chapters(source: Path) -> EpubChapterExtraction:
    from ebooklib.epub import EpubException, EpubReader

    class BoundedReader(EpubReader):
        expanded_size = 0
        reads = 0

        def read_file(self, name):
            # EbookLib reads every manifest resource. Charge repeat references
            # each time, before decompression and allocation of the resource.
            if self.reads == 0:
                if not isinstance(self.zf, ZipFile) or len(self.zf.infolist()) > _MAX_ARCHIVE_ENTRIES:
                    raise BookDocumentError("The EPUB contains too many archive entries.")
            self.reads += 1
            if self.reads > _MAX_ARCHIVE_ENTRIES:
                raise BookDocumentError("The EPUB references too many archive entries.")
            info = self.zf.getinfo(normpath(name))
            self.expanded_size += info.file_size
            if info.file_size > _MAX_DOCUMENT_SIZE or self.expanded_size > _MAX_EPUB_EXPANDED_SIZE:
                raise BookDocumentError("The expanded EPUB is too large to import.")
            return self.zf.read(info)

    reader = BoundedReader(str(source), options={"ignore_ncx": True})
    try:
        book = reader.load()
        reader.process()
        text_size = 0
        if len(book.spine) > _MAX_ARCHIVE_ENTRIES:
            raise BookDocumentError("The EPUB contains too many reading-order entries.")
        items = EpubExtractor.index_manifest_items(book)
        for item_id, _ in book.spine:
            item = items.get(item_id)
            if item is not None:
                text_size += len(item.content)
                if text_size > _MAX_DOCUMENT_SIZE:
                    raise BookDocumentError("The EPUB reading text is too large to import.")
    except (EpubException, AttributeError, KeyError, SyntaxError) as error:
        raise BookDocumentError("Could not read the EPUB. Check that it opens in its usual reader.") from error
    finally:
        if isinstance(getattr(reader, "zf", None), ZipFile):
            reader.zf.close()
    return EpubExtractor.extract_import_chapters(str(source), epub_book=book)


def read_book_document(path: str | Path | None, *, upload_root: str | Path | None = None) -> BookDocument:
    """Load readable chapter text and display styles without fetching linked resources."""
    source = _document_path(path, upload_root)
    format_name = book_document_format(source)
    try:
        size_limit = _MAX_ARCHIVE_SIZE if format_name in {"epub", "docx"} else _MAX_DOCUMENT_SIZE
        if source.stat().st_size > size_limit:
            raise BookDocumentError("The book document is too large to import.")
        if format_name == "epub":
            extraction = _epub_chapters(source)
            document = BookDocument(format_name, extraction.book_title.strip() or source.stem,
                                    tuple(extraction.chapters), tuple(extraction.significant_warnings))
        elif format_name == "txt":
            text = source.read_text(encoding="utf-8-sig")
            document = BookDocument(format_name, source.stem, (EpubTextChapter("", source.name, text),))
        else:
            if format_name == "markdown":
                data, title = _markdown_html(source.read_text(encoding="utf-8-sig"))
            elif format_name == "docx":
                data, title = _word_html(source)
            else:
                data, title = source.read_bytes(), ""
            title, chapters = _html_chapters(data, source, title)
            document = BookDocument(format_name, title, chapters)
    except BookDocumentError:
        raise
    except UnicodeError as error:
        raise BookDocumentError("Could not read the text file. Save it as UTF-8 and try again.") from error
    except (OSError, BadZipFile, ET.ParseError, RuntimeError, TypeError, ValueError) as error:
        raise BookDocumentError("Could not read the book document. Check that it opens in its usual reader.") from error
    if sum(len(chapter.text) for chapter in document.chapters) > MAX_BOOK_TEXT_LENGTH:
        raise BookDocumentError("The book text is too large to import.")
    if not any(chapter.text.strip() for chapter in document.chapters):
        raise BookDocumentError("The book document contains no readable text.")
    return document


def segment_book_document(
        document: BookDocument, settings: BookSegmentationSettings, *, audio_source_kind: str = "generated",
) -> Book:
    language, max_words, strategy, dialogue = settings
    if document.format == "txt":
        groups = PhraseGrouper.text_to_groups(document.text, max_words, strategy=strategy,
                                             pysbd_lang=language, dialog_segmentation=dialogue)
        section_options = {}
    else:
        extraction = EpubChapterExtraction(list(document.chapters), document.title)
        segmented = EpubExtractor.segment_chapters(extraction, max_words, strategy, language, dialogue)
        groups = segmented.phrase_groups
        section_options = {
            "section_start_indices": segmented.section_start_indices,
            "section_titles": [chapter.title for chapter in document.chapters],
        }
    if not groups:
        raise BookDocumentError("The book document produced no readable text segments.")
    book = ProjectTextIOUtil.make_import_book(groups, strategy, max_words, language, dialogue, document.title,
                                             document.source_kind, **section_options)
    book.audio_source_kind = audio_source_kind
    return book


def import_book_document(
        path: str | Path | None, *, settings: BookSegmentationSettings | None = None, language_code: str = "en",
        upload_root: str | Path | None = None,
) -> BookSession:
    """Read and segment a file using browser project settings."""
    from tts_audiobook_tool.web_backend import WebBackendError, new_book_session

    if settings is None:
        settings = BookSegmentationSettings(language_code.strip() or "en", MAX_WORDS_PER_SEGMENT_DEFAULT,
                                            PROJECT_DEFAULT_SEGMENTATION_STRATEGY, True)
    try:
        document = read_book_document(path, upload_root=upload_root)
        book = segment_book_document(document, settings)
    except BookDocumentError as error:
        raise WebBackendError(str(error)) from error
    return new_book_session(book, warnings=document.warnings, project_language=settings.language_code)


def reapply_book_document_formatting(
        book: Book, path: str | Path | None, *, upload_root: str | Path | None = None,
) -> EpubFormatReapplyResult:
    document = read_book_document(path, upload_root=upload_root)
    if not any(chapter.styled is not None and chapter.styled.has_styles for chapter in document.chapters):
        raise BookDocumentError("The replacement document has no supported display formatting.")
    return reapply_chapter_formatting(book, list(document.chapters), list(document.warnings))
