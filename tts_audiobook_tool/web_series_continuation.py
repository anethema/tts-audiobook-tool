"""Remember where a series recording ended and open its unread continuation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
import re

from filelock import FileLock, Timeout

from tts_audiobook_tool.app_support.JsonSaveUtil import JsonArtifactType, JsonSaveUtil
from tts_audiobook_tool.app_types import Book
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup
from tts_audiobook_tool.speaker_assign.roster import name_key
from tts_audiobook_tool.web_backend import BookSession, WebBackendError, close_book_session
from tts_audiobook_tool.web_book_documents import (
    BOOK_DOCUMENT_SUFFIXES, BookDocumentError, book_document_format, import_book_document,
)
from tts_audiobook_tool.web_series_cast import SeriesCastError, _directory, _label


# Preserve the source kind used by existing saved continuation projects.
CONTINUATION_SOURCE = "epub_continuation"
_INDEX = "continuations.json"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_RANGE_TEXT_HASH = re.compile(r"[0-9a-f]{16}")
_DOCUMENT_FORMATS = frozenset(book_document_format("book" + suffix) for suffix in BOOK_DOCUMENT_SUFFIXES)


class SeriesContinuationError(ValueError):
    """A continuation error suitable for display in the browser."""


@dataclass(frozen=True)
class SeriesSpokenEnd:
    """The last verified spoken time and first unread character in the source book."""

    line_index: int
    char_offset: int
    audio_end: float
    segmentation_hash: str | None = None

    def __post_init__(self):
        if (
            type(self.line_index) is not int or self.line_index < 0
            or type(self.char_offset) is not int or self.char_offset < 0
            or type(self.audio_end) not in (int, float) or not isfinite(self.audio_end) or self.audio_end <= 0
            or (self.segmentation_hash is not None and not isinstance(self.segmentation_hash, str))
            or (self.segmentation_hash is not None and not _SHA256.fullmatch(self.segmentation_hash))
        ):
            raise SeriesContinuationError("The saved recording boundary is invalid.")


@dataclass(frozen=True)
class _RecordedBook:
    series: str
    title: str
    digest: str
    language: str
    spoken_end: SeriesSpokenEnd | None
    text_hash: str | None = None
    document_format: str = "epub"


@dataclass(frozen=True)
class ContinuationPreview:
    source: _RecordedBook
    last_spoken: str
    first_unread: str
    section_title: str

    @property
    def series(self) -> str:
        return self.source.series

    @property
    def audio_end(self) -> float:
        assert self.source.spoken_end is not None
        return self.source.spoken_end.audio_end


def _root(root: Path | str | None, *, create: bool = False) -> Path:
    try:
        return _directory(root, create=create)
    except SeriesCastError as exc:
        raise SeriesContinuationError(str(exc)) from exc


def continuation_segmentation_hash(book: Book) -> str:
    """Identify the exact section and line boundaries used by a stopping point."""
    digest = sha256()
    for section in book.sections:
        digest.update(len(section.phrase_groups).to_bytes(8, "big"))
        for group in section.phrase_groups:
            text = group.text.encode("utf-8")
            digest.update(len(text).to_bytes(8, "big"))
            digest.update(text)
    return digest.hexdigest()


def _document_identity(document_path: str | Path) -> tuple[str, str]:
    try:
        path = Path(document_path)
        kind = book_document_format(path)
        if path.is_symlink() or not path.is_file():
            raise OSError
        with path.open("rb") as document:
            return kind, file_digest(document, "sha256").hexdigest()
    except (OSError, TypeError, BookDocumentError) as exc:
        raise SeriesContinuationError("Choose the original book file used to build this series.") from exc


def _read_index(directory: Path) -> dict[tuple[str, str, str], _RecordedBook]:
    path = directory / _INDEX
    try:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise OSError
        if not path.exists():
            return {}
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
        if type(payload["version"]) is not int or payload["version"] != 1 or not isinstance(payload["sources"], list):
            raise ValueError
        result = {}
        for values in payload["sources"]:
            boundary = values["spoken_end"]
            record = _RecordedBook(**{**values, "spoken_end": SeriesSpokenEnd(**boundary) if boundary else None})
            if (
                not isinstance(record.title, str) or not isinstance(record.language, str)
                or not _SHA256.fullmatch(record.digest)
                or (record.text_hash is not None and not _RANGE_TEXT_HASH.fullmatch(record.text_hash))
                or record.document_format not in _DOCUMENT_FORMATS
            ):
                raise ValueError
            key = name_key(_label(record.series, "series name")), record.document_format, record.digest
            if key in result:
                raise ValueError
            result[key] = record
        return result
    except (KeyError, OSError, RecursionError, TypeError, ValueError) as exc:
        raise SeriesContinuationError("The saved continuation sources could not be read.") from exc


def save_series_continuation(
    series: str, document_path: str | Path, session: BookSession, spoken_end: SeriesSpokenEnd | None, *,
    text_hash: str | None = None, root: Path | str | None = None,
) -> None:
    """Record one exact book document under a named series without copying it."""
    try:
        series = _label(series, "series name")
    except SeriesCastError as exc:
        raise SeriesContinuationError(str(exc)) from exc
    if text_hash is not None and (not isinstance(text_hash, str) or not _RANGE_TEXT_HASH.fullmatch(text_hash)):
        raise SeriesContinuationError("The prepared book text identity is invalid.")
    if spoken_end is not None and spoken_end.segmentation_hash is None:
        raise SeriesContinuationError("Prepare the recording again to verify its stopping point.")
    kind, digest = _document_identity(document_path)
    directory = _root(root, create=True)
    lock = directory / ".continuations.lock"
    try:
        if lock.is_symlink() or (lock.exists() and not lock.is_file()):
            raise OSError
        with FileLock(lock, timeout=10, mode=0o600):
            index = _read_index(directory)
            key = name_key(series), kind, digest
            prior = index.get(key)
            if prior is not None:
                if spoken_end is None:
                    return
                if (prior.spoken_end is not None
                        and prior.spoken_end.segmentation_hash == spoken_end.segmentation_hash):
                    old_position = prior.spoken_end.line_index, prior.spoken_end.char_offset
                    if (spoken_end.line_index, spoken_end.char_offset) <= old_position:
                        return
            index[key] = _RecordedBook(series, session.book.title, digest, session.language_code, spoken_end, text_hash, kind)
            error = JsonSaveUtil.save(
                JsonArtifactType.PROJECT_TEXT, directory / _INDEX,
                lambda: {"version": 1, "sources": [asdict(record) for record in index.values()]},
            )
            if error:
                raise SeriesContinuationError("The continuation source could not be saved.")
    except Timeout as exc:
        raise SeriesContinuationError("The continuation sources are busy. Try again.") from exc
    except OSError as exc:
        raise SeriesContinuationError("The continuation source could not be saved.") from exc


def list_continuation_series(*, root: Path | str | None = None) -> list[str]:
    index = _read_index(_root(root))
    series = {key: record.series for (key, _, _), record in index.items()}
    return [series[key] for key in sorted(series)]


def _verified_document(record: _RecordedBook, path: str | Path) -> BookSession:
    if _document_identity(path) != (record.document_format, record.digest):
        raise SeriesContinuationError("This book file differs from the recorded source. Import a sequel as a new book.")
    if record.spoken_end is None or record.spoken_end.segmentation_hash is None:
        raise SeriesContinuationError("Prepare the recording again to verify its stopping point with the current book segmentation.")
    try:
        session = import_book_document(path, language_code=record.language)
    except WebBackendError as exc:
        raise SeriesContinuationError(str(exc)) from exc
    if record.spoken_end.segmentation_hash != continuation_segmentation_hash(session.book):
        close_book_session(session)
        raise SeriesContinuationError("The book segmentation changed. Prepare its recording again to verify a boundary.")
    return session


def _start(book: Book, boundary: SeriesSpokenEnd) -> tuple[int, int]:
    groups = book.phrase_groups
    index, offset = boundary.line_index, boundary.char_offset
    if index >= len(groups) or offset > len(groups[index].text):
        raise SeriesContinuationError("The saved boundary is outside this file's readable text.")
    text = groups[index].text
    if 0 < offset < len(text) and text[offset - 1].isalnum() and text[offset].isalnum():
        raise SeriesContinuationError("The saved boundary falls inside a word.")
    while index < len(groups) and not groups[index].text[offset:].strip():
        index, offset = index + 1, 0
    if index == len(groups):
        raise SeriesContinuationError("The original recording reaches the end of this book. Import the next book file.")
    return index, offset


def preview_series_continuation(
    series: str, document_path: str | Path, *, root: Path | str | None = None,
) -> ContinuationPreview:
    index = _read_index(_root(root))
    record = index.get((name_key(series or ""), *_document_identity(document_path)))
    if record is None:
        raise SeriesContinuationError("Choose the recorded book file for that series, or import a sequel as a new book.")
    boundary = record.spoken_end
    if boundary is None:
        raise SeriesContinuationError("This book file has no confidently verified stopping point.")
    session = _verified_document(record, document_path)
    try:
        groups = session.book.phrase_groups
        first, offset = _start(session.book, boundary)
        last = boundary.line_index
        spoken = "".join(group.text for group in groups[max(0, last - 2):last])
        spoken += groups[last].text[:boundary.char_offset]
        unread = groups[first].text[offset:] + "".join(group.text for group in groups[first + 1:first + 3])
        section_title = next(
            section.title for section, (start, end) in zip(session.book.sections, session.book.section_ranges(), strict=True)
            if start <= first < end
        )
        return ContinuationPreview(record, " ".join(spoken.split())[-360:], " ".join(unread.split())[:360], section_title)
    finally:
        close_book_session(session)


def _trim_group(group: PhraseGroup, offset: int) -> PhraseGroup:
    remaining = []
    for phrase in group.phrases:
        width = len(phrase.text)
        if offset >= width:
            offset -= width
            continue
        remaining.append(Phrase(phrase.text[offset:], phrase.reason) if offset else phrase)
        offset = 0
    return PhraseGroup(remaining, group.voice_index, group.is_dialog, delivery=group.delivery)


def open_series_continuation(
    preview: ContinuationPreview, document_path: str | Path, *, root: Path | str | None = None,
) -> BookSession:
    record = preview.source
    current = _read_index(_root(root)).get((name_key(record.series), record.document_format, record.digest))
    if current != record or record.spoken_end is None:
        raise SeriesContinuationError("Preview the continuation again before opening it.")
    session = _verified_document(record, document_path)
    try:
        first, offset = _start(session.book, record.spoken_end)
        sections = []
        for section, (start, end) in zip(session.book.sections, session.book.section_ranges(), strict=True):
            if end <= first:
                continue
            groups = section.phrase_groups[max(first - start, 0):]
            if start <= first < end and offset:
                groups[0] = _trim_group(groups[0], offset)
            sections.append(replace(section, phrase_groups=groups))
        book = replace(
            session.book, sections=sections, title=f"{record.title or session.book.title} (continuation)",
            text_source_kind=CONTINUATION_SOURCE,
        )
        return replace(session, book=book, analysis_recovery_notice="")
    except Exception:
        close_book_session(session)
        raise
