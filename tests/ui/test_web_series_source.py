from __future__ import annotations

from dataclasses import replace
import logging
from pathlib import Path
from threading import Event

from ebooklib import epub
import numpy as np
import pytest
import soundfile

from tts_audiobook_tool.app_types import Book, BookSection, ConcreteWord
from tts_audiobook_tool.app_types.app_metadata import AppMetadata
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.constants import ABR_VERSION
from tts_audiobook_tool.l import L
from tts_audiobook_tool.speaker_assign.roster import Roster
from tts_audiobook_tool.speaker_assign.utterance_util import UtteranceUtil
from tts_audiobook_tool.web_backend import BookSession, close_book_session, import_epub
from tts_audiobook_tool.web_book_documents import import_book_document
from tts_audiobook_tool.web_series_continuation import continuation_segmentation_hash
from tts_audiobook_tool.web_series_samples import WebSeriesSampleError, find_series_samples
from tts_audiobook_tool import web_series_source


pytestmark = pytest.mark.no_ffmpeg_exe
_NARRATION = "One morning the ferry sailed toward the island before the clouds gathered."
_DIALOGUE = "“Please leave your heavy suitcase beside the ticket counter.”"
_OTHER_TEXT = "Frozen branches hung overhead while her bicycle slid across the abandoned lane."


def _write_epub(path, sections):
    ebook = epub.EpubBook()
    ebook.set_identifier("test-series-book")
    ebook.set_title("The Island Ferry")
    ebook.set_language("en")
    chapters = []
    for index, (title, paragraphs) in enumerate(sections):
        chapter = epub.EpubHtml(title=title, file_name=f"chapter-{index}.xhtml", lang="en")
        chapter.content = "".join(f"<p>{paragraph}</p>" for paragraph in paragraphs)
        ebook.add_item(chapter)
        chapters.append(chapter)
    ebook.add_item(epub.EpubNav())
    ebook.spine = chapters
    ebook.toc = chapters
    epub.write_epub(str(path), ebook)


@pytest.fixture
def book_pair(tmp_path, monkeypatch):
    if getattr(L, "logger", None) is None:
        monkeypatch.setattr(L, "logger", logging.getLogger(__name__), raising=False)
    upload = tmp_path / "upload"
    upload.mkdir()
    work_dir = tmp_path / "private"
    work_dir.mkdir()
    epub_path = upload / "book.epub"
    audio_path = upload / "book.wav"
    _write_epub(epub_path, [("Island", [_NARRATION, _DIALOGUE])])
    time = np.arange(240000) / 24000
    soundfile.write(audio_path, 0.2 * np.sin(2 * np.pi * 340 * time), 24000)
    return epub_path, audio_path, upload, work_dir


def _words(text, *, weak=None):
    return [
        ConcreteWord(index * .36, (index + 1) * .36, word, 0.10 if word == weak else 0.96)
        for index, word in enumerate(text.split())
    ]


def test_prepares_raw_pair_without_copying_audio_and_uses_exact_confident_timing(book_pair, monkeypatch):
    epub_path, audio_path, upload, work_dir = book_pair
    trace = []

    def transcribe(path, language, cancel_event, progress, counted_progress):
        trace.append((path, language))
        return _words(f"{_NARRATION} {_DIALOGUE}", weak="suitcase")

    monkeypatch.setattr(web_series_source, "transcribe_series", transcribe)
    progress = []
    stamp = audio_path.stat().st_mtime_ns
    session, source = web_series_source.prepare_series_source(
        str(epub_path), str(audio_path), upload_root=upload, work_dir=work_dir, on_progress=progress.append,
    )
    try:
        assert trace == [(audio_path, "en")]
        assert source.path == audio_path
        assert audio_path.stat().st_mtime_ns == stamp
        assert source.metadata_path.parent == work_dir
        assert list(work_dir.iterdir()) == [source.metadata_path]
        assert session.book.dialog_line_indices()
        assert any("Whisper" in message for message in progress)
        assert source.spoken_end is None
        metadata = AppMetadata.get_from_json_string(source.metadata_path.read_text(encoding="utf-8"))
        assert isinstance(metadata, AppMetadata)
        assert all(phrase.time_end == 0 for phrase in metadata.timed_phrases if "suitcase" in phrase.text)

        analyzed = replace(session, roster=Roster(()))
        samples = find_series_samples(analyzed, source, upload_root=upload, for_review=True)
        candidate, = samples["NARRATOR"]
        assert candidate.transcript == _NARRATION
    finally:
        close_book_session(session)


def test_overlapping_narrator_word_disqualifies_an_exact_dialogue_match(book_pair, monkeypatch):
    epub_path, audio_path, upload, work_dir = book_pair
    _write_epub(epub_path, [("Island", [_NARRATION, _DIALOGUE, _OTHER_TEXT])])
    words = _words(f"{_NARRATION} {_DIALOGUE} {_OTHER_TEXT}")
    index = len(_NARRATION.split()) - 1
    previous = words[index]
    words[index] = ConcreteWord(previous.start, previous.end + .12, previous.word, previous.probability)
    monkeypatch.setattr(web_series_source, "transcribe_series", lambda *args: words)
    session, source = web_series_source.prepare_series_source(epub_path, str(audio_path), upload_root=upload, work_dir=work_dir)
    try:
        metadata = AppMetadata.get_from_json_string(source.metadata_path.read_text(encoding="utf-8"))
        dialogue = [phrase for phrase in metadata.timed_phrases if "suitcase" in phrase.text]
        assert dialogue and all(phrase.time_end == 0 for phrase in dialogue)
    finally:
        close_book_session(session)


def test_extra_recorded_word_prevents_joining_two_separately_clean_phrases(book_pair, monkeypatch):
    epub_path, audio_path, upload, work_dir = book_pair
    _write_epub(epub_path, [("Island", [_NARRATION, _OTHER_TEXT])])
    words = _words(f"{_NARRATION} huh {_OTHER_TEXT}")
    # Make the extra word fit inside the gap that would normally be joinable.
    at = len(_NARRATION.split())
    words[at] = ConcreteWord(words[at].start, words[at].end - .24, "huh", .99)
    words[at + 1:] = [ConcreteWord(w.start - .24, w.end - .24, w.word, w.probability) for w in words[at + 1:]]
    monkeypatch.setattr(web_series_source, "transcribe_series", lambda *args: words)
    session, source = web_series_source.prepare_series_source(epub_path, str(audio_path), upload_root=upload, work_dir=work_dir)
    try:
        metadata = AppMetadata.get_from_json_string(source.metadata_path.read_text(encoding="utf-8"))
        timed = metadata.timed_phrases
        assert len(timed) == 2
        assert 1 in source.blocked_joins or not all(p.time_end for p in timed)
    finally:
        close_book_session(session)


def test_matching_embedded_abr_skips_whisper(book_pair, monkeypatch):
    epub_path, raw_audio, upload, work_dir = book_pair
    audio_path = raw_audio.with_suffix(".flac")
    samples, rate = soundfile.read(raw_audio)
    soundfile.write(audio_path, samples, rate)
    baseline = import_epub(str(epub_path))
    try:
        words = [TimedPhrase(group.text, index * 4, (index + 1) * 4)
                 for index, group in enumerate(baseline.book.flat_phrase_groups)]
        metadata = AppMetadata(words, baseline.book.title, ABR_VERSION, [], "", False, {}, [])
        assert AppMetadata.save_to_flac(metadata, str(audio_path)) == ""
    finally:
        close_book_session(baseline)

    def unexpected_transcription(*args):
        pytest.fail("An already synchronized Book 1 audiobook should reuse its ABR timing")

    monkeypatch.setattr(web_series_source, "transcribe_series", unexpected_transcription)
    session, source = web_series_source.prepare_series_source(
        str(epub_path), str(audio_path), upload_root=upload, work_dir=work_dir,
    )
    try:
        assert source.path == audio_path
        assert source.metadata_path is None
        assert not list(work_dir.iterdir())
    finally:
        close_book_session(session)


def test_prepares_a_text_document_with_dialogue_segmentation(book_pair, monkeypatch):
    _, audio_path, upload, work_dir = book_pair
    document = upload / "book.txt"
    document.write_text(f"{_NARRATION}\n\n{_DIALOGUE}", encoding="utf-8")
    monkeypatch.setattr(web_series_source, "transcribe_series", lambda *args: _words(f"{_NARRATION} {_DIALOGUE}"))
    session, source = web_series_source.prepare_series_source(
        str(document), str(audio_path), upload_root=upload, work_dir=work_dir,
    )
    try:
        assert session.book.dialog_line_indices()
        metadata = AppMetadata.get_from_json_string(source.metadata_path.read_text(encoding="utf-8"))
        assert any(phrase.time_end > 0 for phrase in metadata.timed_phrases if "suitcase" in phrase.text)
        assert source.spoken_end is not None
    finally:
        close_book_session(session)


def test_rejects_mismatched_pair_and_cleans_imported_session_on_cancellation(book_pair, monkeypatch):
    epub_path, audio_path, upload, work_dir = book_pair
    imported = []

    def record_import(path, **options):
        session = import_book_document(path, **options)
        imported.append(session)
        return session

    monkeypatch.setattr(web_series_source, "import_book_document", record_import)
    monkeypatch.setattr(web_series_source, "transcribe_series", lambda *args: _words(
        "A researcher measured ice across ten mountain regions and checked the values against last year's report."
    ))
    with pytest.raises(WebSeriesSampleError, match="could not match enough"):
        web_series_source.prepare_series_source(str(epub_path), str(audio_path), upload_root=upload, work_dir=work_dir)

    cancel = Event()

    def transcribe_and_cancel(*args):
        cancel.set()
        return _words(f"{_NARRATION} {_DIALOGUE}")

    monkeypatch.setattr(web_series_source, "transcribe_series", transcribe_and_cancel)
    with pytest.raises(WebSeriesSampleError, match="Stopped"):
        web_series_source.prepare_series_source(
            str(epub_path), str(audio_path), upload_root=upload, work_dir=work_dir, cancel_event=cancel,
        )
    assert len(imported) == 2
    assert all(not Path(session.attribution_dir).exists() for session in imported)
    assert not list(work_dir.iterdir())


@pytest.mark.parametrize("interior", [False, True])
@pytest.mark.parametrize("abr", [False, True])
def test_prepares_only_the_recorded_passage_with_original_line_numbers(book_pair, monkeypatch, interior, abr):
    epub_path, audio_path, upload, work_dir = book_pair
    chapters = [("The Recording", [_NARRATION, _DIALOGUE, _OTHER_TEXT]), ("Afterward", [_OTHER_TEXT] * 12)]
    if interior:
        chapters.insert(0, ("Before", [_OTHER_TEXT] * 10))
        chapters[1][1].insert(0, _OTHER_TEXT)
    _write_epub(epub_path, chapters)
    full = import_epub(str(epub_path))
    try:
        lines = full.book.flat_phrase_groups
        first_line = next(index for index, group in enumerate(lines) if _NARRATION in group.text)
        end_line = next(index + 1 for index, group in enumerate(lines) if "suitcase" in group.text)
        title = full.book.sections[UtteranceUtil.section_of_line(full.book, first_line)].title
        if abr:
            audio = audio_path.with_suffix(".flac")
            waveform, rate = soundfile.read(audio_path)
            soundfile.write(audio, waveform, rate)
            timed = [TimedPhrase(line.text, 0, 0) for line in lines]
            timed[first_line] = TimedPhrase(lines[first_line].text, 1, 5)
            timed[end_line - 1] = TimedPhrase(lines[end_line - 1].text, 5, 9)
            timed = [TimedPhrase("Archive recording.", 0, 1), *timed, TimedPhrase("End excerpt.", 9, 10)]
            metadata = AppMetadata(timed, full.book.title, ABR_VERSION, [], "", False, {}, [])
            assert AppMetadata.save_to_flac(metadata, str(audio)) == ""
            audio_path = audio
            monkeypatch.setattr(web_series_source, "transcribe_series", lambda *args: pytest.fail("ABR timing is valid"))
        else:
            # This edition has spoken credits outside the recorded book text.
            monkeypatch.setattr(web_series_source, "transcribe_series", lambda *args: _words(
                f"Archive recording. {_NARRATION} {_DIALOGUE} End excerpt."
            ))
        session, source = web_series_source.prepare_series_source(
            str(epub_path), str(audio_path), upload_root=upload, work_dir=work_dir,
        )
        try:
            assert (source.line_offset, source.line_end) == (first_line, end_line)
            assert source.book_text_hash == UtteranceUtil.range_text_hash(full.book, 0, len(lines))
            assert [line.text for line in session.book.flat_phrase_groups] == [line.text for line in lines[first_line:end_line]]
            assert [section.title for section in session.book.sections] == [title]
            assert source.spoken_end.line_index == end_line - 1
            assert source.spoken_end.char_offset == len(lines[end_line - 1].text)
            assert source.spoken_end.audio_end == pytest.approx(9 if abr else 23 * .36)
            assert source.spoken_end.segmentation_hash == continuation_segmentation_hash(full.book)
            candidate, = find_series_samples(replace(session, roster=Roster(())), source, upload_root=upload, for_review=True)["NARRATOR"]
            assert (candidate.first_line, candidate.last_line) == (first_line + 1, first_line + 1)
            assert candidate.transcript == _NARRATION
        finally:
            close_book_session(session)
    finally:
        close_book_session(full)


@pytest.mark.parametrize("abr", [False, True])
def test_preserves_unread_words_when_recording_stops_mid_utterance(book_pair, monkeypatch, abr):
    epub_path, audio_path, upload, work_dir = book_pair
    _write_epub(epub_path, [("The Recording", [_NARRATION, _DIALOGUE, _OTHER_TEXT])])
    recorded_dialogue = "“Please leave your heavy suitcase beside"
    if abr:
        waveform, rate = soundfile.read(audio_path)
        audio_path = audio_path.with_suffix(".flac")
        soundfile.write(audio_path, waveform, rate)
        timed = [TimedPhrase(_NARRATION, 0, 4), TimedPhrase(recorded_dialogue, 4, 6)]
        assert AppMetadata.save_to_flac(AppMetadata(timed, "", ABR_VERSION, [], "", False, {}, []), str(audio_path)) == ""
    else:
        monkeypatch.setattr(web_series_source, "transcribe_series", lambda *args: _words(f"{_NARRATION} {recorded_dialogue}"))
    session, source = web_series_source.prepare_series_source(
        str(epub_path), str(audio_path), upload_root=upload, work_dir=work_dir,
    )
    try:
        assert len(session.book.flat_phrase_groups) == 2
        if not abr:
            metadata = AppMetadata.get_from_json_string(source.metadata_path.read_text(encoding="utf-8"))
            assert isinstance(metadata, AppMetadata)
            assert metadata.timed_phrases[1].time_end == 0
        assert source.spoken_end.line_index == 1
        assert session.book.flat_phrase_groups[1].text[source.spoken_end.char_offset:].strip() == "the ticket counter.”"
    finally:
        close_book_session(session)


def _refrain_book(tmp_path):
    intro = " ".join(f"item{index}" for index in range(100)) + " "
    refrain = "we will walk through the gates together"
    lines = [intro, refrain + " ", "An intervening chapter. ", refrain + " ", "Subsequent text."]
    groups = [PhraseGroup([Phrase(line, Reason.SENTENCE)]) for line in lines]
    return BookSession(Book([BookSection(groups)]), str(tmp_path), project_language="en"), intro, refrain


@pytest.mark.parametrize("abr", [False, True])
def test_continuation_includes_a_repeated_refrain_at_the_anchored_end(tmp_path, abr):
    session, intro, refrain = _refrain_book(tmp_path)
    if abr:
        metadata = AppMetadata([TimedPhrase(intro, 0, 35), TimedPhrase(refrain, 35, 38)], "", ABR_VERSION, [], "", False, {}, [])
        first, end, spoken = web_series_source._abr_passage(session, metadata, 38)
        timestamp = 38
    else:
        words = _words(intro + refrain)
        _, _, first, end, spoken = web_series_source._synchronize(session, words, None, audio_duration=40)
        timestamp = words[-1].end
    assert (first, end) == (0, 2)
    assert spoken is not None
    assert (spoken.line_index, spoken.char_offset) == (1, len(refrain) + 1)
    assert spoken.audio_end == pytest.approx(timestamp)


@pytest.mark.parametrize("abr", [False, True])
def test_unexplained_speech_after_match_withholds_a_continuation_point(tmp_path, abr):
    session, intro, _ = _refrain_book(tmp_path)
    tail = "Between worlds language differs every single word."
    if abr:
        metadata = AppMetadata([TimedPhrase(intro, 0, 35), TimedPhrase(tail, 35, 55)], "", ABR_VERSION, [], "", False, {}, [])
        first, end, spoken = web_series_source._abr_passage(session, metadata, 55)
    else:
        _, _, first, end, spoken = web_series_source._synchronize(session, _words(intro + tail), None, audio_duration=55)
    assert (first, end) == (0, 1)
    assert spoken is None


def test_recording_duration_limits_continuation_even_if_whisper_has_no_tail_words(book_pair, monkeypatch):
    document, audio, upload, work_dir = book_pair
    soundfile.write(audio, np.zeros(205 * 8000), 8000)
    monkeypatch.setattr(web_series_source, "transcribe_series", lambda *args: _words(f"{_NARRATION} {_DIALOGUE}"))
    session, source = web_series_source.prepare_series_source(
        str(document), str(audio), upload_root=upload, work_dir=work_dir,
    )
    try:
        assert source.line_end == 2
        assert source.spoken_end is None
    finally:
        close_book_session(session)


@pytest.mark.parametrize("abr", [False, True])
def test_rejects_an_ambiguous_recording_that_could_be_two_passages(book_pair, monkeypatch, abr):
    epub_path, audio_path, upload, work_dir = book_pair
    _write_epub(epub_path, [("One", [_NARRATION, _DIALOGUE]), ("Afterward", [_OTHER_TEXT]),
                             ("Two", [_NARRATION, _DIALOGUE])])
    if abr:
        waveform, rate = soundfile.read(audio_path)
        audio_path = audio_path.with_suffix(".flac")
        soundfile.write(audio_path, waveform, rate)
        timed = [TimedPhrase(_NARRATION, 0, 4), TimedPhrase(_DIALOGUE, 4, 8)]
        assert AppMetadata.save_to_flac(AppMetadata(timed, "", ABR_VERSION, [], "", False, {}, []), str(audio_path)) == ""
    else:
        monkeypatch.setattr(web_series_source, "transcribe_series", lambda *args: _words(f"{_NARRATION} {_DIALOGUE}"))
    with pytest.raises(WebSeriesSampleError, match="passage"):
        web_series_source.prepare_series_source(str(epub_path), str(audio_path), upload_root=upload, work_dir=work_dir)


@pytest.mark.parametrize("abr", [False, True])
def test_ignores_a_mid_recording_interruption_that_matches_a_distant_chapter(book_pair, monkeypatch, abr):
    epub_path, audio_path, upload, work_dir = book_pair
    closing = "Sunlight reflected off the silver water as the last passengers climbed aboard."
    interruption = "Behold six bright amber moons."
    _write_epub(epub_path, [("The Recording", [_NARRATION, _DIALOGUE, closing]),
                             ("Much Later", [_OTHER_TEXT] * 10 + [interruption])])
    time = np.arange(360000) / 24000
    if abr:
        audio_path = audio_path.with_suffix(".flac")
    soundfile.write(audio_path, 0.2 * np.sin(2 * np.pi * 340 * time), 24000)
    if abr:
        timed = [TimedPhrase(_NARRATION, 0, 4), TimedPhrase(interruption, 4, 5.2),
                 TimedPhrase(_DIALOGUE, 5.2, 9.2), TimedPhrase(closing, 9.2, 13.2)]
        assert AppMetadata.save_to_flac(AppMetadata(timed, "", ABR_VERSION, [], "", False, {}, []), str(audio_path)) == ""
    else:
        monkeypatch.setattr(web_series_source, "transcribe_series", lambda *args: _words(
            f"{_NARRATION} {interruption} {_DIALOGUE} {closing}"
        ))
    session, source = web_series_source.prepare_series_source(
        str(epub_path), str(audio_path), upload_root=upload, work_dir=work_dir,
    )
    try:
        assert source.line_end == 3
        assert len(session.book.sections) == 1
        samples = find_series_samples(replace(session, roster=Roster(())), source, upload_root=upload, for_review=True)
        assert {sample.transcript for sample in samples["NARRATOR"]} == {_NARRATION, closing}
    finally:
        close_book_session(session)
