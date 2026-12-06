import asyncio
from dataclasses import replace
from functools import partial
import json
import logging
from pathlib import Path
import shutil
from zipfile import ZipFile

from ebooklib import epub
import pytest

from tts_audiobook_tool.speaker_assign.utterance_util import UtteranceUtil
from tts_audiobook_tool.app_types import BookSection
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.l import L
from tts_audiobook_tool.web_backend import close_book_session, import_epub
from tts_audiobook_tool.web_book_documents import import_book_document
from tts_audiobook_tool.web_series_continuation import (
    CONTINUATION_SOURCE,
    SeriesContinuationError,
    SeriesSpokenEnd,
    continuation_segmentation_hash,
    list_continuation_series,
    open_series_continuation,
    preview_series_continuation,
    save_series_continuation,
)


_START = "the wind fell and Mara asked for the lantern"
_FOLLOWING = "They crossed the river the next morning."


def write_epub(path: Path, *, tail: str = _FOLLOWING) -> None:
    book = epub.EpubBook()
    book.set_identifier("series-continuation-example")
    book.set_title("The Lantern")
    book.set_language("en")
    chapters = []
    for index, (title, paragraph) in enumerate((
        ("The night watch", f"First the stars came out, then {_START}."),
        ("The river", tail),
    )):
        chapter = epub.EpubHtml(title=title, file_name=f"chapter-{index}.xhtml", lang="en")
        chapter.content = f"<p>{paragraph}</p>"
        book.add_item(chapter)
        chapters.append(chapter)
    book.add_item(epub.EpubNav())
    book.spine = book.toc = chapters
    epub.write_epub(str(path), book)


@pytest.fixture
def recording(tmp_path, monkeypatch):
    if getattr(L, "logger", None) is None:
        monkeypatch.setattr(L, "logger", logging.getLogger(__name__), raising=False)
    path = tmp_path / "source.epub"
    write_epub(path)
    session = import_epub(str(path))
    try:
        yield path, session
    finally:
        close_book_session(session)


def _position(session, text, seconds):
    line = next(index for index, group in enumerate(session.book.phrase_groups) if text in group.text)
    offset = session.book.phrase_groups[line].text.index(text)
    return SeriesSpokenEnd(line, offset, seconds, continuation_segmentation_hash(session.book))


def _text_hash(session):
    return UtteranceUtil.range_text_hash(session.book, 0, len(session.book.phrase_groups))


def test_exact_epub_identity_and_in_line_continuation(recording, tmp_path):
    path, source = recording
    root = tmp_path / "series"
    cutoff = _position(source, _START, 41.3)
    save_series_continuation("The Lantern Series", path, source, cutoff, text_hash=_text_hash(source), root=root)
    index = root / "continuations.json"
    legacy = json.loads(index.read_text(encoding="utf-8"))
    legacy["sources"][0].pop("document_format")
    index.write_text(json.dumps(legacy), encoding="utf-8")
    assert list_continuation_series(root=root) == ["The Lantern Series"]
    renamed = tmp_path / "renamed.epub"
    shutil.copyfile(path, renamed)
    preview = preview_series_continuation("the lantern series", renamed, root=root)
    assert preview.audio_end == 41.3
    assert preview.last_spoken.endswith("then")
    assert preview.first_unread.startswith(_START)
    continuation = open_series_continuation(preview, renamed, root=root)
    try:
        assert continuation.book.title == "The Lantern (continuation)"
        assert continuation.book.text_source_kind == CONTINUATION_SOURCE
        assert continuation.book.phrase_groups[0].text.strip() == f"{_START}."
        assert continuation.book.sections[-1].phrase_groups[-1].text.strip() == _FOLLOWING
        assert "the stars came out" in source.book.phrase_groups[cutoff.line_index].text
        assert continuation.roster is None and not continuation.attributions.ranges
    finally:
        close_book_session(continuation)

    sequel = tmp_path / "different.epub"
    write_epub(sequel, tail="They took the train instead.")
    with pytest.raises(SeriesContinuationError, match="sequel"):
        preview_series_continuation("The Lantern Series", sequel, root=root)
    with pytest.raises(SeriesContinuationError, match="differs"):
        open_series_continuation(preview, sequel, root=root)


@pytest.mark.parametrize("suffix", [".txt", ".docx"])
def test_continuation_reopens_the_same_text_or_word_document_by_content(tmp_path, suffix):
    path = tmp_path / f"The Lantern{suffix}"
    paragraphs = (f"First the stars came out, then {_START}.", _FOLLOWING)
    if suffix == ".txt":
        path.write_text("\n\n".join(paragraphs), encoding="utf-8")
    else:
        with ZipFile(path, "w") as package:
            package.writestr("[Content_Types].xml", (
                '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                '<Override PartName="/word/document.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                '</Types>'
            ))
            package.writestr("_rels/.rels", (
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
                'Target="word/document.xml"/></Relationships>'
            ))
            content = "".join(f"<w:p><w:r><w:t>{paragraph}</w:t></w:r></w:p>" for paragraph in paragraphs)
            package.writestr("word/document.xml", (
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
                f"{content}</w:body></w:document>"
            ))
    root = tmp_path / "series"
    source = import_book_document(path)
    try:
        save_series_continuation("Lantern", path, source, _position(source, _START, 41.3),
                                 text_hash=_text_hash(source), root=root)
    finally:
        close_book_session(source)
    renamed = tmp_path / f"copy{suffix.upper()}"
    shutil.copyfile(path, renamed)
    preview = preview_series_continuation("Lantern", renamed, root=root)
    continuation = open_series_continuation(preview, renamed, root=root)
    try:
        assert continuation.book.title == "The Lantern (continuation)"
        assert continuation.book.phrase_groups[0].text.strip().startswith(_START)
    finally:
        close_book_session(continuation)

    different_format = tmp_path / "another.md"
    shutil.copyfile(path, different_format)
    with pytest.raises(SeriesContinuationError, match="differs"):
        open_series_continuation(preview, different_format, root=root)
    if suffix == ".txt":
        renamed.write_text(renamed.read_text(encoding="utf-8"), encoding="utf-8-sig")
    else:
        with ZipFile(renamed, "a") as package:
            package.comment = b"Same document contents, different source file"
    with pytest.raises(SeriesContinuationError, match="differs"):
        open_series_continuation(preview, renamed, root=root)


def test_verified_boundary_can_advance_but_does_not_move_backward(recording, tmp_path):
    path, source = recording
    root = tmp_path / "series"
    earlier = _position(source, _START, 22.0)
    later = _position(source, _FOLLOWING, 44.0)

    def save(boundary):
        save_series_continuation("Lantern", path, source, boundary, text_hash=_text_hash(source), root=root)

    save(None)
    assert list_continuation_series(root=root) == ["Lantern"]
    with pytest.raises(SeriesContinuationError, match="confidently"):
        preview_series_continuation("Lantern", path, root=root)
    save(earlier)
    prior_preview = preview_series_continuation("Lantern", path, root=root)
    save(later)
    save(None)
    save(earlier)
    with pytest.raises(SeriesContinuationError, match="again"):
        open_series_continuation(prior_preview, path, root=root)
    preview = preview_series_continuation("Lantern", path, root=root)
    assert preview.audio_end == 44.0
    assert preview.first_unread == _FOLLOWING


def test_same_file_cannot_open_with_regrouped_lines_and_unchanged_flat_text(recording, tmp_path, monkeypatch):
    path, fixture = recording
    root = tmp_path / "series"

    def grouped(*lines):
        groups = [PhraseGroup([Phrase(line, Reason.SENTENCE)]) for line in lines]
        return replace(fixture, book=replace(fixture.book, sections=[BookSection(groups, "Chapter")]))

    original = grouped("Alpha ", "River Peace Crow. ", "Delta.")
    regrouped = grouped("Alpha River ", "Peace Crow. ", "Delta.")
    assert _text_hash(original) == _text_hash(regrouped)
    assert continuation_segmentation_hash(original.book) != continuation_segmentation_hash(regrouped.book)
    verified = _position(original, "Peace", 42.0)
    save_series_continuation("Lantern", path, original, verified, text_hash=_text_hash(original), root=root)
    monkeypatch.setattr("tts_audiobook_tool.web_series_continuation.import_book_document", lambda *_, **__: original)
    preview = preview_series_continuation("Lantern", path, root=root)
    assert preview.first_unread.startswith("Peace Crow.")

    monkeypatch.setattr("tts_audiobook_tool.web_series_continuation.import_book_document", lambda *_, **__: regrouped)
    with pytest.raises(SeriesContinuationError, match="segmentation changed"):
        preview_series_continuation("Lantern", path, root=root)
    with pytest.raises(SeriesContinuationError, match="segmentation changed"):
        open_series_continuation(preview, path, root=root)


def test_legacy_cutoff_requires_fresh_verification_and_accepts_same_position_refresh(recording, tmp_path):
    path, source = recording
    root = tmp_path / "series"
    verified = _position(source, _START, 41.3)
    save_series_continuation("Lantern", path, source, verified, text_hash=_text_hash(source), root=root)
    index = root / "continuations.json"
    contents = json.loads(index.read_text(encoding="utf-8"))
    del contents["sources"][0]["spoken_end"]["segmentation_hash"]
    index.write_text(json.dumps(contents), encoding="utf-8")

    save_series_continuation("Lantern", path, source, None, text_hash=_text_hash(source), root=root)
    assert list_continuation_series(root=root) == ["Lantern"]
    assert json.loads(index.read_text(encoding="utf-8")) == contents
    with pytest.raises(SeriesContinuationError, match="Prepare the recording again"):
        preview_series_continuation("Lantern", path, root=root)
    with pytest.raises(SeriesContinuationError, match="Prepare the recording again"):
        save_series_continuation("Lantern", path, source, replace(verified, segmentation_hash=None), root=root)

    save_series_continuation("Lantern", path, source, verified, text_hash=_text_hash(source), root=root)
    preview = preview_series_continuation("Lantern", path, root=root)
    assert preview.audio_end == verified.audio_end
    assert preview.first_unread.startswith(_START)


def test_completed_epub_has_no_continuation(recording, tmp_path):
    path, source = recording
    root = tmp_path / "series"
    groups = source.book.phrase_groups
    cutoff = SeriesSpokenEnd(len(groups) - 1, len(groups[-1].text), 79.0, continuation_segmentation_hash(source.book))
    save_series_continuation("Lantern", path, source, cutoff, root=root)
    with pytest.raises(SeriesContinuationError, match="end of this book"):
        preview_series_continuation("Lantern", path, root=root)


def test_gradio_preview_and_confirmation_open_a_new_project(recording, tmp_path, monkeypatch):
    gr = pytest.importorskip("gradio", minversion="6.17.3")
    from gradio.state_holder import SessionState

    from tts_audiobook_tool import gradio_app, web_series_cast, web_voice_panel, web_voices
    from tts_audiobook_tool.web_render import RenderVoice

    path, source = recording
    root, voice_root = tmp_path / "series", tmp_path / "voices"
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    narrator = web_voices.create_voice(RenderVoice(name="Continuing narrator"), root=voice_root)
    web_series_cast.save_series_role("Lantern", "Narrator", narrator.voice_id, narrator=True, root=root, voice_root=voice_root)
    save_series_continuation("Lantern", path, source, _position(source, _START, 20), root=root)
    for method in (list_continuation_series, preview_series_continuation, open_series_continuation):
        monkeypatch.setattr(gradio_app, method.__name__, partial(method, root=root))
    monkeypatch.setattr(gradio_app, "list_series", partial(web_series_cast.list_series, root=root))
    monkeypatch.setattr(gradio_app, "apply_series_cast", partial(web_series_cast.apply_series_cast, root=root, voice_root=voice_root))
    monkeypatch.setattr(web_voice_panel, "scoped_voice_labels", partial(web_series_cast.scoped_voice_labels, root=root))
    monkeypatch.setattr(web_voice_panel, "list_voices", partial(web_voices.list_voices, root=voice_root))
    app = gradio_app.build_app()
    app.has_launched = True
    state = SessionState(app)
    request = gr.Request(session_hash="continuation-test")
    file = {"path": str(path), "meta": {"_type": "gradio.FileData"}}

    async def run(name, values):
        event = next(fn for fn in app.fns.values() if fn.name == name)
        result = await app.process_api(event, values, state, request=request)
        return event, result["data"]

    async def exercise():
        await run("refresh_continuation_choices", [None])
        open_event = next(fn for fn in app.fns.values() if fn.name == "load_continuation_book")
        state[open_event.inputs[0]._id] = source
        _, preview_result = await run("show_continuation_preview", ["Lantern", file, "document"])
        assert preview_result[-2].startswith(_START)
        assert state[open_event.inputs[0]._id] is source
        event, opened = await run("load_continuation_book", [None, None, "Lantern", file, "", "document"])
        continuation = state[event.outputs[0]._id]
        try:
            assert continuation.book.phrase_groups[0].text.strip() == f"{_START}."
            assert continuation.project_dir != source.project_dir
            updates = {
                component.value if isinstance(component, gr.Button) else getattr(component, "label", None): value
                for component, value in zip(event.outputs, opened, strict=True)
            }
            assert updates["Voice library scope"]["value"] == "series:Lantern"
            assert updates["Saved voice"]["value"] == narrator.voice_id
            assert updates["Use subtle Breeze direction for unassigned characters"] is False
            assert updates["Ask the LLM for dialogue performance cues"] is True
            assert updates["Generate or resume audiobook"]["interactive"] is True
        finally:
            close_book_session(continuation)

    asyncio.run(exercise())
