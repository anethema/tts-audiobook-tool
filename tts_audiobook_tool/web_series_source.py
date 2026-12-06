"""Synchronize a Book 1 document and audiobook for the series voice workflow."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from itertools import accumulate
from math import isfinite
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Event
from typing import TYPE_CHECKING

from tts_audiobook_tool.app_types import Word
from tts_audiobook_tool.app_types.app_metadata import AppMetadata
from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.constants import ABR_VERSION
from tts_audiobook_tool.enhance.enhance_anchored_alignment import STATUS_TIMED, align_phrases_detailed, tokenize
from tts_audiobook_tool.enhance.enhance_text import flatten_book, make_app_metadata_sections
from tts_audiobook_tool.sound.audio_decoder import AudioDecodeError, AudioDecoder
from tts_audiobook_tool.speaker_assign.utterance_util import UtteranceUtil
from tts_audiobook_tool.text_ops.language_util import normalize_language_code
from tts_audiobook_tool.web_backend import BookSession, WebBackendError, close_book_session
from tts_audiobook_tool.web_book_documents import import_book_document
from tts_audiobook_tool.web_series_samples import (
    SeriesSource, WebSeriesSampleError, _ABR_SUFFIXES, _matched_line_range, _match_tokens, _metadata_phrases,
    _read_metadata, _source_identity, _timed_text, _timing_flags, _token_ranges, _tokenize,
)
from tts_audiobook_tool.web_series_transcription import transcribe_series
from tts_audiobook_tool.web_tools import WebToolsError, _check_cancelled

if TYPE_CHECKING:
    from tts_audiobook_tool.web_series_continuation import SeriesSpokenEnd


_MIN_RECORDING_MATCH = 0.75
_MIN_PASSAGE_MATCH = 0.68
_MIN_CONTEXT_MATCH = 0.50
_MIN_WORD_CONFIDENCE = 0.20
_MIN_AVERAGE_CONFIDENCE = 0.65
_TIMESTAMP_EPSILON = 0.0001
_MAX_TRAILING_PAUSE = 0.15
_END_CONTEXT_TOKENS = 6
_END_MIN_WORD_CONFIDENCE = 0.50
_END_MIN_AVERAGE_CONFIDENCE = 0.80
_END_MAX_TAIL_SECONDS = 180.0
_OUTRO_PREFIX = re.compile(
    r"^(?:end (?:of (?:the )?)?(?:excerpt|preview|sample)\b|"
    r"this (?:has been|is) (?:\w+ ){1,10}production\b|you have been listening to\b|"
    r"audible hopes you have enjoyed\b|(?:narrated|read|performed|produced) by\b)"
)
_OUTRO_BOOK_CONTEXT_TOKENS = 200
_OUTRO_CONTEXT_TOKENS = 64


def _crop_session(session: BookSession, first: int, end: int) -> BookSession:
    if first == 0 and end == len(session.book.flat_phrase_groups):
        return session
    sections = []
    for section, (start_line, end_line) in zip(session.book.sections, session.book.section_ranges(), strict=True):
        start = max(first, start_line)
        stop = min(end, end_line)
        if stop > start:
            sections.append(replace(section, phrase_groups=section.phrase_groups[start - start_line:stop - start_line]))
    return replace(session, book=replace(session.book, sections=sections))


def _last_exact_position(matches: range | list[int]) -> int | None:
    end = next(index for index in range(len(matches) - 1, -1, -1) if matches[index] >= 0)
    start = end - _END_CONTEXT_TOKENS + 1
    if (start >= 0 and matches[start] >= 0
            and all(matches[index] == matches[end] - end + index for index in range(start, end))):
        return end
    return None


def _extend_terminal_matches(matches: range | list[int], recorded: list[str], book: list[str]) -> None:
    if isinstance(matches, range):
        return
    last = next(index for index in range(len(matches) - 1, -1, -1) if matches[index] >= 0)
    next_book = matches[last] + 1
    for index in range(last + 1, len(recorded)):
        if next_book == len(book) or recorded[index] != book[next_book]:
            break
        matches[index] = next_book
        next_book += 1


def _explained_tail(tail: list[str], book_words: list[str], next_book: int) -> bool:
    if not tail:
        return True
    # A format marker or production credit can follow the story. Speech with
    # no such marker could be part of the book that failed to align.
    opening = " ".join(tail[:20])
    if opening != "the end" and not _OUTRO_PREFIX.match(opening):
        return False
    nearby = book_words[next_book:next_book + _OUTRO_BOOK_CONTEXT_TOKENS]
    contexts = {tuple(nearby[i:i + _END_CONTEXT_TOKENS]) for i in range(len(nearby) - _END_CONTEXT_TOKENS + 1)}
    tail = tail[:_OUTRO_CONTEXT_TOKENS]
    return not any(tuple(tail[i:i + _END_CONTEXT_TOKENS]) in contexts
                   for i in range(len(tail) - _END_CONTEXT_TOKENS + 1))


def _spoken_end(
        session: BookSession, line_offsets: list[int], last_token: int, audio_end: float,
        tokenize_text: Callable[[str], list[str]],
) -> SeriesSpokenEnd | None:
    line = bisect_right(line_offsets, last_token) - 1
    text = session.book.flat_phrase_groups[line].text
    pieces = [(match, tokenize_text(match.group())) for match in re.finditer(r"\S+", text)]
    words = tokenize_text(text)
    if [word for _, tokens in pieces for word in tokens] != words:
        return None
    recorded = last_token - line_offsets[line] + 1
    count = 0
    for match, tokens in pieces:
        count += len(tokens)
        if count == recorded and tokens:
            offset = len(text) if count == len(words) else match.end()
            while offset < len(text) and text[offset].isspace():
                offset += 1
            from tts_audiobook_tool.web_series_continuation import SeriesSpokenEnd, continuation_segmentation_hash

            return SeriesSpokenEnd(line, offset, audio_end, continuation_segmentation_hash(session.book))
    return None


def _abr_passage(
        session: BookSession, metadata: AppMetadata, duration: float,
) -> tuple[int, int, SeriesSpokenEnd | None]:
    book_words, line_offsets = _token_ranges([group.text for group in session.book.flat_phrase_groups])
    phrases = _metadata_phrases(metadata)
    source_words, phrase_offsets = _token_ranges([_timed_text(phrase, duration) for phrase in phrases])
    matches = _match_tokens(source_words, book_words)
    _extend_terminal_matches(matches, source_words, book_words)
    first, end = _matched_line_range(line_offsets, matches)
    position = _last_exact_position(matches)
    if position is None:
        return first, end, None
    phrase_index = bisect_right(phrase_offsets, position) - 1
    phrase_start, phrase_end = phrase_offsets[phrase_index:phrase_index + 2]
    audio_end = phrases[phrase_index].time_end
    tail = source_words[position + 1:]
    unverified_tail = any(
        phrase.text.strip() and (phrase.time_start != 0 or phrase.time_end != 0) and not _timed_text(phrase, duration)
        for phrase in phrases[phrase_index + 1:]
    )
    if (position + 1 != phrase_end or matches[phrase_start] < 0 or duration - audio_end > _END_MAX_TAIL_SECONDS
            or not _timing_flags(phrases, duration)[phrase_index]
            or unverified_tail
            or not _explained_tail(tail, book_words, matches[position] + 1)
            or any(matches[i] != matches[position] - position + i for i in range(phrase_start, position))):
        return first, end, None
    return first, end, _spoken_end(session, line_offsets, matches[position], audio_end, _tokenize)


def _whisper_spoken_end(
        session: BookSession, words: list[Word], word_offsets: list[int], line_offsets: list[int],
        matches: range | list[int], tokenize_text: Callable[[str], list[str]],
        *, transcript_words: list[str], book_words: list[str], audio_duration: float | None,
) -> SeriesSpokenEnd | None:
    position = _last_exact_position(matches)
    if position is None:
        return None
    last_word = bisect_right(word_offsets, position) - 1
    first_word = bisect_right(word_offsets, position - _END_CONTEXT_TOKENS + 1) - 1
    recent = words[first_word:last_word + 1]
    audio_end = recent[-1].end
    tail = transcript_words[position + 1:]
    if (audio_duration is None or not 0 <= audio_duration - audio_end <= _END_MAX_TAIL_SECONDS
            or word_offsets[last_word + 1] != position + 1
            or not _explained_tail(tail, book_words, matches[position] + 1)
            or not all(word.probability >= _END_MIN_WORD_CONFIDENCE for word in recent)
            or sum(word.probability for word in recent) < _END_MIN_AVERAGE_CONFIDENCE * len(recent)):
        return None
    return _spoken_end(session, line_offsets, matches[position], audio_end, tokenize_text)


def _synchronize(
        session: BookSession, words: list[Word], cancel_event: Event | None, *, audio_duration: float | None = None,
        blocked_joins: set[int] | None = None,
) -> tuple[BookSession, AppMetadata, int, int, SeriesSpokenEnd | None]:
    code = session.language_code
    words = sorted(
        (word for word in words if isfinite(word.start) and isfinite(word.end) and 0 <= word.start < word.end),
        key=lambda word: word.start,
    )
    if not words:
        raise WebSeriesSampleError("Whisper found no usable speech in the Book 1 audiobook.")
    def tokenize_text(text: str) -> list[str]:
        return tokenize(text, code)

    transcript_words, word_offsets = _token_ranges([word.word for word in words], tokenize_text)
    book_words, line_offsets = _token_ranges(
        [group.text for group in session.book.flat_phrase_groups], tokenize_text,
    )
    try:
        token_matches = _match_tokens(
            transcript_words, book_words, minimum_coverage=_MIN_CONTEXT_MATCH,
            minimum_source_passage=_MIN_CONTEXT_MATCH, minimum_book_passage=_MIN_CONTEXT_MATCH,
        )
    except WebSeriesSampleError as error:
        raise WebSeriesSampleError("Whisper could not match enough of the recording to a clear passage in Book 1.") from error
    _extend_terminal_matches(token_matches, transcript_words, book_words)
    first_line, end_line = _matched_line_range(line_offsets, token_matches)
    first_token = next(position for position in token_matches if position >= 0)
    last_token = next(position for position in reversed(token_matches) if position >= 0)
    spoken_end = _whisper_spoken_end(
        session, words, word_offsets, line_offsets, token_matches, tokenize_text,
        transcript_words=transcript_words, book_words=book_words, audio_duration=audio_duration,
    )
    session = _crop_session(session, first_line, end_line)
    flattened = flatten_book(session.book)
    alignment = align_phrases_detailed(flattened.phrases, words, code)
    _check_cancelled(cancel_event)
    if alignment.did_interrupt:
        raise WebSeriesSampleError("Stopped.")
    matches = sum(item.matched_count for item in alignment.phrase_alignments)
    if (matches < _MIN_PASSAGE_MATCH * (last_token - first_token + 1)
            or matches < _MIN_RECORDING_MATCH * len(transcript_words)):
        raise WebSeriesSampleError("Whisper could not match enough of the recording to a clear passage in Book 1.")

    starts = [word.start for word in words]
    # A preceding word can start outside a proposed cut and still be audible
    # inside it. Include every earlier word, including overlapping ASR words.
    prior_ends = [0.0, *accumulate((word.end for word in words), max)]
    timings = []
    shared_words = 0
    previous_word_end = None
    for phrase, evidence in zip(alignment.timed_phrases, alignment.phrase_alignments, strict=True):
        _check_cancelled(cancel_event)
        # The shared aligner also times fuzzy and reconstructed phrases. A
        # cloning reference needs the complete line and its actual words.
        if evidence.status == STATUS_TIMED and evidence.matched_count == evidence.token_count > 0:
            start = bisect_left(starts, phrase.time_start - _TIMESTAMP_EPSILON)
            end = bisect_left(starts, phrase.time_end - _TIMESTAMP_EPSILON)
            spoken = words[start:end]
            if (spoken and prior_ends[start] <= spoken[0].start + _TIMESTAMP_EPSILON
                    and (end == len(words) or prior_ends[end] <= words[end].start + _TIMESTAMP_EPSILON)
                    and prior_ends[end] <= phrase.time_end + _TIMESTAMP_EPSILON
                    and all(word.probability >= _MIN_WORD_CONFIDENCE for word in spoken)
                    and sum(word.probability for word in spoken) >= _MIN_AVERAGE_CONFIDENCE * len(spoken)
                    and tokenize(" ".join(word.word for word in spoken), code) == tokenize(phrase.text, code)):
                # Both lines can match independently even when the recording
                # has an extra spoken word in the gap between them.
                if blocked_joins is not None and previous_word_end is not None and previous_word_end != start:
                    blocked_joins.add(len(timings))
                previous_word_end = end
                end_time = min(phrase.time_end, prior_ends[end] + _MAX_TRAILING_PAUSE)
                timings.append(TimedPhrase(phrase.text, spoken[0].start, end_time, fmt=phrase.fmt))
                shared_words += evidence.token_count
                continue
        previous_word_end = None
        timings.append(TimedPhrase(phrase.text, 0, 0, fmt=phrase.fmt))
    if not shared_words:
        raise WebSeriesSampleError("Whisper found no confidently matched phrases for Book 1 reference clips.")
    metadata = AppMetadata(
        timings, session.book.title, ABR_VERSION, [], "", False, {},
        make_app_metadata_sections(session.book, len(timings)), "conversion",
    )
    return session, metadata, first_line, end_line, spoken_end


def prepare_series_source(
        document_path: str | None, audio_path: str | None, *, upload_root: str | Path, work_dir: Path,
        language: str = "en", cancel_event: Event | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_counted_progress: Callable[[str, float], None] | None = None,
) -> tuple[BookSession, SeriesSource]:
    """Import the book document and prepare trustworthy timings against the unchanged audio upload."""
    identity = _source_identity(audio_path, upload_root, raw=True)
    audio = identity[0]
    code = normalize_language_code(language or "") or "en"
    session = None
    metadata_path = None
    prepared = False
    try:
        _check_cancelled(cancel_event)
        if on_progress:
            on_progress("Reading the Book 1 document")
        session = import_book_document(document_path, language_code=code, upload_root=upload_root)
        text_hash = UtteranceUtil.range_text_hash(session.book, 0, len(session.book.flat_phrase_groups))
        source = SeriesSource(audio, None, identity)
        metadata = _read_metadata(source) if audio.suffix.lower() in _ABR_SUFFIXES else None
        try:
            with AudioDecoder(str(audio)) as decoder:
                duration = decoder.duration
        except AudioDecodeError as error:
            raise WebSeriesSampleError("The audiobook’s audio could not be decoded.") from error
        blocked_joins: set[int] = set()
        if metadata is not None:
            if duration is None or not isfinite(duration) or duration <= 0:
                raise WebSeriesSampleError("The audiobook’s audio duration could not be determined.")
            first_line, end_line, spoken_end = _abr_passage(session, metadata, duration)
            session = _crop_session(session, first_line, end_line)
            if on_progress:
                on_progress("Using the audiobook’s synchronized text")
        else:
            words = transcribe_series(audio, code, cancel_event, on_progress, on_counted_progress)
            _check_cancelled(cancel_event)
            if on_progress:
                on_progress("Aligning the Book 1 text with Whisper’s transcript")
            session, metadata, first_line, end_line, spoken_end = _synchronize(
                session, words, cancel_event, audio_duration=duration, blocked_joins=blocked_joins,
            )
            with NamedTemporaryFile(
                    mode="w", encoding="utf-8", prefix="book-1-timings-", suffix=".json", dir=work_dir, delete=False,
            ) as sidecar:
                metadata_path = Path(sidecar.name)
                sidecar.write(metadata.to_json_string())
        source = SeriesSource(audio, metadata_path, identity, first_line, end_line, text_hash, spoken_end,
                              blocked_joins=frozenset(blocked_joins))
        _check_cancelled(cancel_event)
        _source_identity(source, upload_root)
        prepared = True
        return session, source
    except (OSError, WebBackendError, WebToolsError) as error:
        raise WebSeriesSampleError(str(error) if isinstance(error, (WebToolsError, WebBackendError)) else (
            "Could not save the synchronized Book 1 timings."
        )) from error
    finally:
        if not prepared:
            close_book_session(session)
            if metadata_path is not None:
                with suppress(OSError):
                    metadata_path.unlink(missing_ok=True)
