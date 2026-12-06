from __future__ import annotations

from copy import deepcopy
import logging
from zipfile import ZipFile

from ebooklib import epub
import pytest

from tts_audiobook_tool import web_book_documents
from tts_audiobook_tool.app_types import BookSegmentationSettings, SegmentationStrategy
from tts_audiobook_tool.l import L
from tts_audiobook_tool.text_ops.epub_extractor import EpubExtractor
from tts_audiobook_tool.text_ops.phrase_grouper import PhraseGrouper
from tts_audiobook_tool.web_backend import close_book_session
from tts_audiobook_tool.web_book_documents import (
    BOOK_DOCUMENT_SUFFIXES, BookDocumentError, book_document_format, import_book_document,
    read_book_document, reapply_book_document_formatting, segment_book_document,
)


_SETTINGS = BookSegmentationSettings("en", 17, SegmentationStrategy.SENTENCE, True)


@pytest.fixture(autouse=True)
def app_logger(monkeypatch):
    if getattr(L, "logger", None) is None:
        monkeypatch.setattr(L, "logger", logging.getLogger(__name__), raising=False)


def _phrase_signature(groups):
    return [(group.is_dialog, [(phrase.text, phrase.reason, phrase.fmt) for phrase in group.phrases]) for group in groups]


def test_legacy_epub_and_utf8_text_keep_the_active_segmentation(tmp_path):
    book = epub.EpubBook()
    book.set_identifier("test-book")
    book.set_title("The island")
    book.set_language("en")
    chapter = epub.EpubHtml(title="The bank", file_name="island.xhtml", lang="en")
    chapter.content = '<h1>The bank</h1><p>“Come ashore,” she said. The fog was <i>thick</i>.</p>'
    book.add_item(chapter)
    book.add_item(epub.EpubNav())
    book.spine = [chapter]
    book.toc = [chapter]
    source = tmp_path / "Story.EPUB"
    epub.write_epub(str(source), book)
    old = EpubExtractor.import_epub(str(source), _SETTINGS.max_words_per_segment, _SETTINGS.strategy, "en", True)
    session = import_book_document(source, settings=_SETTINGS, upload_root=tmp_path)
    try:
        assert session.book.title == old.book_title
        assert session.book.text_source_kind == "epub"
        assert session.book.segmentation_settings == _SETTINGS
        assert _phrase_signature(session.book.phrase_groups) == _phrase_signature(old.phrase_groups)
    finally:
        close_book_session(session)

    source = tmp_path / "Story.txt"
    text = "The fog was thick.\n\n“Come ashore,” she said.\n"
    source.write_text(text, encoding="utf-8-sig")
    document = read_book_document(source)
    parsed = segment_book_document(document, _SETTINGS, audio_source_kind="pre_existing")
    original = PhraseGrouper.text_to_groups(text, 17, strategy=_SETTINGS.strategy, pysbd_lang="en", dialog_segmentation=True)
    assert document.text == text
    assert (parsed.title, parsed.text_source_kind, parsed.audio_source_kind) == ("Story", "plain_text", "pre_existing")
    assert parsed.segmentation_settings == _SETTINGS
    assert _phrase_signature(parsed.phrase_groups) == _phrase_signature(original)


def test_markdown_chapters_metadata_and_inline_styles(tmp_path):
    source = tmp_path / "formatted.markdown"
    source.write_text(
        '---\ntitle: "A day out"\nauthor: Unspoken credit\n---\n'
        '# Crossing\n\nThe river was **deep**. It was *cold*.\n\n'
        '<script>UNSPOKEN_SCRIPT</script>\n\n'
        '# Arrival\n\nThe passengers [stepped ashore](https://example.invalid/hidden).\n',
        encoding="utf-8",
    )
    document = read_book_document(source)
    assert document.title == "A day out"
    assert [chapter.title for chapter in document.chapters] == ["Crossing", "Arrival"]
    assert "deep" in document.text and "stepped ashore" in document.text
    assert not any(value in document.text for value in ("**", "Unspoken credit", "UNSPOKEN_SCRIPT", "https:"))
    book = segment_book_document(document, _SETTINGS)
    marked = "".join(phrase.fmt or "" for group in book.phrase_groups for phrase in group.phrases)
    assert "<b>deep</b>" in marked
    assert "<i>cold</i>" in marked

    unmarked = deepcopy(book)
    for group in unmarked.phrase_groups:
        for phrase in group.phrases:
            phrase.fmt = None
    result = reapply_book_document_formatting(unmarked, source, upload_root=tmp_path)
    assert result.num_paired_sections == 2
    assert _phrase_signature(unmarked.phrase_groups) == _phrase_signature(book.phrase_groups)

    no_style = tmp_path / "plain.txt"
    no_style.write_text(document.text, encoding="utf-8")
    with pytest.raises(BookDocumentError, match="no supported display formatting"):
        reapply_book_document_formatting(unmarked, no_style)
    assert _phrase_signature(unmarked.phrase_groups) == _phrase_signature(book.phrase_groups)


@pytest.mark.parametrize("suffix", ["html", "htm", "xhtml"])
def test_html_title_sections_styles_and_visible_text(tmp_path, suffix):
    source = tmp_path / f"book.{suffix}"
    source.write_text(
        "<html><head><title>My book</title><style>.slant {font-style: italic}</style>"
        '<link rel="stylesheet" href="https://example.invalid/network.css"></head>'
        '<body><nav>JUNK_NAV</nav><h1>The title page</h1><h2>First chapter</h2>'
        '<p>He <span class="slant">waited</span> quietly.<br>“I am here,” she said.</p>'
        '<p hidden>JUNK_HIDDEN</p><p style="display: none">JUNK_STYLE</p><style>JUNK_CSS</style>'
        '<script>JUNK_SCRIPT</script><h2>Second chapter</h2><p>It was <u>late</u>.</p>'
        '<iframe src="https://example.invalid/embedded">JUNK_FRAME</iframe><footer>JUNK_FOOTER</footer></body></html>',
        encoding="utf-8",
    )
    document = read_book_document(source)
    assert document.title == "My book"
    assert [item.title for item in document.chapters] == ["", "First chapter", "Second chapter"]
    assert "JUNK_" not in document.text
    assert "quietly.\n“I am here,”" in document.text
    assert book_document_format(source) == "html"
    book = segment_book_document(document, _SETTINGS)
    marked = "".join(phrase.fmt or "" for group in book.phrase_groups for phrase in group.phrases)
    assert "<i>waited</i>" in marked
    assert "<u>late</u>" in marked
    assert book.dialog_line_indices()


def _write_word(path, namespace):
    with ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", f'''<w:document xmlns:w="{namespace}"><w:body>
            <w:p><w:pPr><w:pStyle w:val="Chapter"/></w:pPr><w:r><w:t>Landing</w:t></w:r></w:p>
            <w:p><w:r><w:t xml:space="preserve">It was </w:t></w:r>
              <w:r><w:rPr><w:b/><w:i/></w:rPr><w:t>dark</w:t></w:r><w:r><w:t>.</w:t><w:br/></w:r>
              <w:ins><w:r><w:t>He left.</w:t></w:r></w:ins>
              <w:del><w:r><w:t>JUNK_DELETED</w:t></w:r></w:del>
              <w:r><w:rPr><w:vanish/></w:rPr><w:t>JUNK_HIDDEN</w:t></w:r>
              <w:r><w:instrText>JUNK_FIELD</w:instrText></w:r></w:p>
            <w:p><w:pPr><w:pStyle w:val="Chapter"/></w:pPr><w:r><w:t>Afterward</w:t></w:r></w:p>
            <w:tbl><w:tr><w:tc><w:p><w:r><w:t>A table entry.</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
            </w:body></w:document>''')
        archive.writestr("word/styles.xml", f'''<w:styles xmlns:w="{namespace}">
            <w:style w:styleId="Chapter"><w:name w:val="Book chapter"/>
            <w:pPr><w:outlineLvl w:val="0"/></w:pPr></w:style></w:styles>''')
        archive.writestr("docProps/core.xml", '<coreProperties xmlns:dc="http://purl.org/dc/elements/1.1/">'
                         '<dc:title>The Word Book</dc:title></coreProperties>')
        archive.writestr("word/comments.xml", "JUNK_COMMENT")


@pytest.mark.parametrize("namespace", ["http://schemas.openxmlformats.org/wordprocessingml/2006/main",
                                       "http://purl.oclc.org/ooxml/wordprocessingml/main"])
def test_word_preserves_text_headings_and_runs_without_internal_xml(tmp_path, namespace):
    source = tmp_path / "book.DOCX"
    _write_word(source, namespace)
    document = read_book_document(source, upload_root=tmp_path)
    assert document.title == "The Word Book"
    assert [chapter.title for chapter in document.chapters] == ["Landing", "Afterward"]
    assert "It was dark.\nHe left." in document.text
    assert "A table entry." in document.text
    assert "JUNK_" not in document.text
    book = segment_book_document(document, _SETTINGS)
    marked = "".join(phrase.fmt or "" for group in book.phrase_groups for phrase in group.phrases)
    assert "<b><i>dark</i></b>" in marked


def test_unavailable_invalid_and_unsupported_sources_fail_safely(tmp_path):
    upload = tmp_path / "uploads"
    upload.mkdir()
    source = tmp_path / "other.txt"
    source.write_text("Not an upload", encoding="utf-8")
    with pytest.raises(BookDocumentError, match="upload field"):
        read_book_document(source, upload_root=upload)
    invalid_epub = upload / "not-an-archive.epub"
    invalid_epub.write_text("This is ordinary text.", encoding="utf-8")
    with pytest.raises(BookDocumentError, match="Could not read the EPUB"):
        read_book_document(invalid_epub, upload_root=upload)
    with pytest.raises(BookDocumentError, match="Word document"):
        book_document_format("unsupported.pdf")
    assert {book_document_format("book" + suffix) for suffix in BOOK_DOCUMENT_SUFFIXES} == {
        "epub", "txt", "markdown", "html", "docx",
    }

    source = upload / "bad.docx"
    with ZipFile(source, "w") as archive:
        archive.writestr("word/document.xml", '<!DOCTYPE w:document [<!ENTITY launch SYSTEM "file:///system.ini">]>'
                         '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                         '<w:body><w:p><w:r><w:t>&launch;</w:t></w:r></w:p></w:body></w:document>')
    with pytest.raises(BookDocumentError, match="unsupported XML declaration"):
        read_book_document(source, upload_root=upload)


def test_book_upload_checks_file_size_before_reading(tmp_path, monkeypatch):
    source = tmp_path / "book.txt"
    source.write_text("The book starts here.", encoding="utf-8")
    monkeypatch.setattr(web_book_documents, "_MAX_DOCUMENT_SIZE", source.stat().st_size - 1)
    with pytest.raises(BookDocumentError, match="document is too large"):
        read_book_document(source, upload_root=tmp_path)


def test_epub_import_checks_cumulative_expanded_bytes(tmp_path, monkeypatch):
    book = epub.EpubBook()
    book.set_identifier("test-budget")
    book.set_title("The island")
    book.set_language("en")
    chapter = epub.EpubHtml(title="The bank", file_name="island.xhtml", lang="en")
    chapter.content = "<h1>The bank</h1><p>We crossed the river.</p>"
    book.add_item(chapter)
    book.add_item(epub.EpubNav())
    book.spine = [chapter]
    book.toc = [chapter]
    source = tmp_path / "Story.epub"
    epub.write_epub(str(source), book)
    with ZipFile(source) as archive:
        resources = [archive.getinfo(name).file_size for name in (
            "META-INF/container.xml", "EPUB/content.opf", "EPUB/island.xhtml", "EPUB/nav.xhtml",
        )]
    assert "We crossed the river." in read_book_document(source).text
    monkeypatch.setattr(web_book_documents, "_MAX_EPUB_EXPANDED_SIZE", sum(resources) - 1)
    with pytest.raises(BookDocumentError, match="expanded EPUB is too large"):
        read_book_document(source, upload_root=tmp_path)
