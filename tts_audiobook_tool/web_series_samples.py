"""Find single-role voice reference clips in a synchronized ABR audiobook."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import blake2s
from math import isfinite
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Event
from typing import TYPE_CHECKING
from unicodedata import normalize

import numpy as np
import soundfile

from tts_audiobook_tool.app_types.app_metadata import AppMetadata
from tts_audiobook_tool.app_types.phrase import Reason
from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.sound.audio_decoder import AudioDecodeError, AudioDecoder
from tts_audiobook_tool.text_ops.quote_spans import (
    DOUBLE_QUOTE_STYLES, find_paragraph_chained_quote_spans, find_quote_spans,
)
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType
from tts_audiobook_tool.web_model_setup import model_profiles
from tts_audiobook_tool.web_series_delivery import (
    SeriesDeliveryContext, SeriesDeliveryEvidence, SeriesDeliveryFeatures, measure_series_delivery, rank_series_delivery,
)
from tts_audiobook_tool.web_tools import AUDIO_SUFFIXES, WebToolsError, _uploaded_audio

if TYPE_CHECKING:
    from tts_audiobook_tool.app_types import Book
    from tts_audiobook_tool.web_backend import BookSession
    from tts_audiobook_tool.web_series_continuation import SeriesSpokenEnd
    from tts_audiobook_tool.web_series_review_llm import SeriesDeliveryJudgment, SeriesReviewCandidate


_ABR_SUFFIXES = (".m4b", ".m4a", ".flac")
_TOKEN = re.compile(r"[^\W_]+")
_QUOTE_IN_NARRATION = re.compile(r'["“”„«»「」『』]')
_DIALOGUE_QUOTE = re.compile(r'["“”„]')
_PARAGRAPH_BREAK = re.compile(r"[\r\n]+")
_CONTEXT_WORDS = 5
_MAX_UNANCHORED_RUN = 128
_LOCAL_EDIT_WORDS = 32
_MIN_RECORDING_COVERAGE = 0.75
_MIN_RECORDED_PASSAGE_COVERAGE = 0.85
_MIN_BOOK_PASSAGE_COVERAGE = 0.68
_MAX_SECONDS = 20.0
_PREFERRED_SECONDS = 17.5
_MAX_JOIN_GAP = 0.25
_TIME_EPSILON = 0.00001
_SAMPLE_RATE = 24000
_MAX_SAMPLES_PER_ROLE = 3
_MAX_REVIEW_SAMPLES_PER_ROLE = 18
_SPLICE_PAUSE = 0.12
_REFERENCE_FLOOR = 10.0
_PROBE_TIME_BUCKETS = 12
_PROBE_LENGTH_BUCKETS = 3
_MAX_CHECKS_PER_ROLE = 48
_MAX_LEAVES_PER_SAMPLE = 64
_SourceIdentity = tuple[Path, int, int]


class WebSeriesSampleError(ValueError):
    """A reference sample error safe to display in the browser."""


@dataclass(frozen=True)
class SeriesSource:
    """The original upload and any timings generated for it in a private workspace."""

    path: Path
    metadata_path: Path | None
    _identity: _SourceIdentity = field(repr=False)
    line_offset: int = 0
    line_end: int | None = None
    book_text_hash: str | None = None
    spoken_end: SeriesSpokenEnd | None = None
    blocked_joins: frozenset[int] = frozenset()
    transcript_only: bool = False


@dataclass(frozen=True)
class SeriesSample:
    role_id: str
    start: float
    end: float
    transcript: str
    first_line: int
    last_line: int
    section_title: str
    _source_identity: _SourceIdentity | None = field(default=None, repr=False, compare=False)
    delivery_reason: str = ""
    delivery_cautions: tuple[str, ...] = ()
    delivery_rank: float = field(default=0.0, repr=False)
    review_verdict: str = ""
    review_reason: str = ""
    auto_save: bool = True
    review_speaker_fit: str = ""
    review_speaker_reason: str = ""

    parts: tuple[SeriesSample, ...] = ()

    @property
    def source_parts(self) -> tuple[SeriesSample, ...]:
        return self.parts or (self,)

    @property
    def duration(self) -> float:
        if not self.parts:
            return self.end - self.start
        return sum(part.end - part.start for part in self.parts) + _SPLICE_PAUSE * (len(self.parts) - 1)


@dataclass(frozen=True)
class _Span:
    phrase: TimedPhrase
    role_id: str
    first_token: int
    end_token: int
    first_line: int
    last_line: int
    section: int
    blocked_before: bool = False


def _source_identity(
        path: str | SeriesSource | None, upload_root: str | Path, *, raw: bool = False,
) -> _SourceIdentity:
    prepared = path if isinstance(path, SeriesSource) else None
    source_path = str(path.path) if isinstance(path, SeriesSource) else path
    raw = raw or (prepared is not None and prepared.metadata_path is not None)
    try:
        source = _uploaded_audio(source_path, upload_root, AUDIO_SUFFIXES if raw else _ABR_SUFFIXES)
        stat = source.stat()
    except (OSError, TypeError, WebToolsError) as error:
        detail = "Upload the Book 1 audiobook in a supported audio format." if raw else (
            "Upload the synchronized Book 1 ABR audiobook (M4B, M4A or FLAC)."
        )
        raise WebSeriesSampleError(detail) from error
    identity = source, stat.st_size, stat.st_mtime_ns
    if prepared is not None and identity != prepared._identity:
        raise WebSeriesSampleError("The audiobook changed after synchronization. Prepare Book 1 again.")
    return identity


def _read_metadata(source: SeriesSource) -> AppMetadata | None:
    try:
        if source.metadata_path is None:
            return AppMetadata.load_from_file(str(source.path))
        result = AppMetadata.get_from_json_string(source.metadata_path.read_text(encoding="utf-8"))
        return result if isinstance(result, AppMetadata) else None
    except (OSError, ValueError, TypeError, RecursionError) as error:
        raise WebSeriesSampleError("The audiobook’s synchronized text could not be read.") from error


def _metadata_phrases(metadata: AppMetadata) -> list[TimedPhrase]:
    return [phrase for item in metadata.timed_phrases for phrase in (item if isinstance(item, list) else [item])]


def _timed_text(phrase: TimedPhrase, duration: float) -> str:
    if 0 <= phrase.time_start < phrase.time_end <= duration + _TIME_EPSILON:
        return phrase.text
    return ""


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(normalize("NFKC", text).casefold())


def _token_ranges(
        texts: list[str], tokenize: Callable[[str], list[str]] = _tokenize,
) -> tuple[list[str], list[int]]:
    words: list[str] = []
    offsets = [0]
    for text in texts:
        words.extend(tokenize(text))
        offsets.append(len(words))
    return words, offsets


def _unique_contexts(
        words: list[str], recorded: dict[tuple[str, ...], int] | None = None,
) -> dict[tuple[str, ...], int]:
    starts: dict[tuple[str, ...], int] = {}
    for start in range(len(words) - _CONTEXT_WORDS + 1):
        context = tuple(words[start:start + _CONTEXT_WORDS])
        if recorded is None or recorded.get(context, -1) >= 0:
            starts[context] = -1 if context in starts else start
    return starts


def _ordered_match_positions(matches: list[int]) -> list[int]:
    """Keep the longest sequence whose recording and book positions both advance."""
    destinations: list[int] = []
    tails: list[int] = []
    predecessors = [-1] * len(matches)
    for index, destination in enumerate(matches):
        if destination < 0:
            continue
        slot = bisect_left(destinations, destination)
        if slot:
            predecessors[index] = tails[slot - 1]
        if slot == len(tails):
            destinations.append(destination)
            tails.append(index)
        else:
            destinations[slot] = destination
            tails[slot] = index

    positions = []
    index = tails[-1] if tails else -1
    while index >= 0:
        positions.append(index)
        index = predecessors[index]
    return positions[::-1]


def _recorded_passage(matches: list[int]) -> list[int]:
    """Join ordered evidence across local edits while rejecting isolated passages."""
    blocks = []
    for position in _ordered_match_positions(matches):
        if blocks:
            previous = blocks[-1][-1]
            recording_gap = position - previous
            book_gap = matches[position] - matches[previous]
            if (max(book_gap, recording_gap) <= _MAX_UNANCHORED_RUN
                    and abs(book_gap - recording_gap) <= max(_LOCAL_EDIT_WORDS, min(book_gap, recording_gap) * 0.6)):
                blocks[-1].append(position)
                continue
        blocks.append([position])

    first = best_first = best_end = 0
    score = best_score = 0.0
    for index, block in enumerate(blocks):
        if index:
            previous = blocks[index - 1][-1]
            recording_gap = block[0] - previous
            book_gap = matches[block[0]] - matches[previous]
            # Extra recorded words often come from commentary or transcription
            # errors. Skipped book text costs more because a distant recap
            # should not extend the passage to another chapter or volume.
            difference = book_gap - recording_gap
            cost = difference if difference > 0 else -difference / 4
            # Similar gap lengths alone are not evidence of continuity.
            cost += max(0, min(book_gap, recording_gap) - _LOCAL_EDIT_WORDS) / 2
            if score <= cost:
                first, score = index, 0.0
            else:
                score -= cost
        score += len(block)
        if score > best_score:
            best_first, best_end, best_score = first, index + 1, score
    return [position for block in blocks[best_first:best_end] for position in block]


def _match_tokens(
        source: list[str], book: list[str], *, minimum_coverage: float = _MIN_RECORDING_COVERAGE,
        minimum_source_passage: float = _MIN_RECORDED_PASSAGE_COVERAGE,
        minimum_book_passage: float = _MIN_BOOK_PASSAGE_COVERAGE,
) -> range | list[int]:
    """Map the recorded text to one passage using unique, ordered context."""
    if not source or not book:
        raise WebSeriesSampleError("The active book and audiobook need readable synchronized text.")
    if source == book:
        return range(len(source))

    source_starts = _unique_contexts(source)
    book_starts = _unique_contexts(book, source_starts)
    matches = [-1] * len(source)
    for context, source_start in source_starts.items():
        book_start = book_starts.get(context, -1)
        if source_start < 0 or book_start < 0:
            continue
        for offset in range(_CONTEXT_WORDS):
            index = source_start + offset
            destination = book_start + offset
            matches[index] = destination if matches[index] in (-1, destination) else -2

    best = _recorded_passage(matches)
    if (not best or len(best) < minimum_coverage * len(source)
            or len(best) < minimum_source_passage * (best[-1] - best[0] + 1)
            or len(best) < minimum_book_passage * (matches[best[-1]] - matches[best[0]] + 1)):
        raise WebSeriesSampleError("The audiobook’s synchronized text does not match a clearly identifiable Book 1 passage.")
    result = [-1] * len(matches)
    for position in best:
        result[position] = matches[position]
    return result


def _matched_line_range(line_offsets: list[int], matches: range | list[int]) -> tuple[int, int]:
    first = next(position for position in matches if position >= 0)
    last = next(position for position in reversed(matches) if position >= 0)
    return bisect_right(line_offsets, first) - 1, bisect_right(line_offsets, last)


def _has_clear_quote_boundaries(quote: str) -> bool:
    """Allow a repeated opener at the start of each paragraph of one speech."""
    first, *continuations = _PARAGRAPH_BREAK.split(quote[1:-1])
    if _DIALOGUE_QUOTE.search(first):
        return False
    for paragraph in continuations:
        paragraph = paragraph.lstrip()
        if not paragraph.startswith(quote[0]) or _DIALOGUE_QUOTE.search(paragraph[1:]):
            return False
    return True


def _quoted_lines(book: Book) -> set[int]:
    """Find lines whose words all lie within one unambiguous quotation."""
    quoted = set()
    for first_line, section in zip(book.section_start_indices(), book.sections, strict=True):
        texts = [group.text for group in section.phrase_groups]
        text = "".join(texts)
        spans = sorted((
            *find_quote_spans(text, styles=DOUBLE_QUOTE_STYLES, paragraph_scoped=True),
            *find_paragraph_chained_quote_spans(text, styles=DOUBLE_QUOTE_STYLES),
        ), key=lambda span: (span.start, -span.end))
        quotes = [span for span in spans if span.depth == 0 and _has_clear_quote_boundaries(text[span.start:span.end])]
        quote_index = offset = 0
        for line, group_text in enumerate(texts, start=first_line):
            end = offset + len(group_text)
            while quote_index < len(quotes) and quotes[quote_index].end <= offset:
                quote_index += 1
            if quote_index < len(quotes):
                span = quotes[quote_index]
                if (span.start < end and _TOKEN.search(text, max(offset, span.start), min(end, span.end))
                        and not _TOKEN.search(text, offset, max(offset, span.start))
                        and not _TOKEN.search(text, span.end, end)):
                    quoted.add(line)
            offset = end
    return quoted


def _line_roles(session: BookSession, *, transcript_only: bool = False) -> list[str | None]:
    assert session.roster is not None
    narrator = session.roster.narrator
    narrator_id = narrator.id if narrator is not None else "NARRATOR"
    named = session.roster.ids | {narrator_id}
    groups = session.book.flat_phrase_groups
    if transcript_only:
        # Whisper provides no reliable quotation markup. Every role including the
        # narrator must have an explicit, unambiguous transcript attribution.
        roles = [None] * len(groups)
        for utterance in session.attributions.by_first_line(session.book).values():
            if not utterance.uncertain and utterance.speaker in named:
                for line in utterance.lines:
                    roles[line] = utterance.speaker
        return roles
    quoted = _quoted_lines(session.book)
    attributions = {}
    for utterance in session.attributions.by_first_line(session.book).values():
        speaker = narrator_id if utterance.speaker == "NARRATOR" else utterance.speaker
        # An attribution can cover several lines. If any part falls outside clear
        # dialogue, the remaining lines do not independently identify the speaker.
        role = speaker if (not utterance.uncertain and speaker in named
                           and all(line in quoted and groups[line].is_dialog for line in utterance.lines)) else None
        attributions.update(dict.fromkeys(utterance.lines, role))
    roles = []
    for index, group in enumerate(groups):
        if group.is_dialog:
            role = attributions.get(index)
        elif index not in attributions and index not in quoted and _QUOTE_IN_NARRATION.search(group.text) is None:
            role = narrator_id
        else:
            role = None
        roles.append(role)
    return roles


def _timing_flags(phrases: list[TimedPhrase], duration: float) -> list[bool]:
    intersects = [0 <= phrase.time_start < min(phrase.time_end, duration) for phrase in phrases]
    usable = [item and phrase.time_end <= duration + _TIME_EPSILON for item, phrase in zip(intersects, phrases)]
    latest_end = 0.0
    for index, phrase in enumerate(phrases):
        if intersects[index]:
            usable[index] &= phrase.time_start + _TIME_EPSILON >= latest_end
            latest_end = max(latest_end, phrase.time_end)
    next_start = duration
    for index in range(len(phrases) - 1, -1, -1):
        phrase = phrases[index]
        if intersects[index]:
            usable[index] &= phrase.time_end <= next_start + _TIME_EPSILON
            next_start = min(next_start, phrase.time_start)
    return usable


def _aligned_spans(
        session: BookSession, metadata: AppMetadata, audio_duration: float, *, prepared_locally: bool = False,
        blocked_joins: frozenset[int] = frozenset(), transcript_only: bool = False,
) -> list[_Span | None]:
    groups = session.book.flat_phrase_groups
    book_words, line_offsets = _token_ranges([group.text for group in groups])
    phrases = _metadata_phrases(metadata)
    texts = [phrase.text if prepared_locally else _timed_text(phrase, audio_duration) for phrase in phrases]
    source_words, source_offsets = _token_ranges(texts)
    if prepared_locally and source_words != book_words:
        raise WebSeriesSampleError("The Book 1 text changed after synchronization. Prepare it again.")
    matches = _match_tokens(source_words, book_words)
    roles = _line_roles(session, transcript_only=transcript_only)
    sections = session.book.section_start_indices()
    source_breaks = {section.end_index - 1 for section in metadata.sections} if metadata.has_break_audio else set()
    book_breaks = {index for index, group in enumerate(groups) if (
        group.phrases and group.last_reason >= Reason.SPACE_BREAK
    )} if metadata.has_break_audio else set()
    spans: list[_Span | None] = [None] * len(phrases)
    for index, (phrase, usable) in enumerate(zip(phrases, _timing_flags(phrases, audio_duration))):
        start, end = source_offsets[index:index + 2]
        if not usable or start == end or index in source_breaks:
            continue
        book_start = matches[start]
        book_end = book_start + end - start
        if book_start < 0 or not all(matches[i] == book_start + i - start for i in range(start, end)):
            continue
        first = bisect_right(line_offsets, book_start) - 1
        last = bisect_right(line_offsets, book_end - 1) - 1
        section = bisect_right(sections, first) - 1
        role = roles[first]
        if (role is None or bisect_right(sections, last) - 1 != section
                or any(roles[line] != role for line in range(first, last + 1))
                or any(line in book_breaks and line_offsets[line + 1] <= book_end for line in range(first, last + 1))):
            continue
        spans[index] = _Span(phrase, role, book_start, book_end, first, last, section, index in blocked_joins)
    return spans


def reference_duration_limits(model_id: str) -> tuple[float, float]:
    """Return the minimum source speech and maximum final reference length."""
    catalog_id = next((profile.catalog_id for profile in model_profiles() if profile.model_id == model_id), model_id)
    model = TtsModelType.get_by_id(catalog_id or "none")
    maximum = min(_MAX_SECONDS, float(model.value.ui.get("voice_sample_max_duration_s", _MAX_SECONDS)))
    minimum = max(_REFERENCE_FLOOR, float(model.value.ui.get("voice_sample_min_duration_s", 0)))
    if maximum < minimum:
        raise WebSeriesSampleError(
            f"This model allows at most {maximum:g} seconds per reference. Series references require {minimum:g} seconds."
        )
    return minimum, maximum


def reference_minimum_duration(model_id: str) -> float:
    """Required source speech before any silence added at edit points."""
    return reference_duration_limits(model_id)[0]


def _ends_sentence(text: str) -> bool:
    return text.rstrip().rstrip('"”’»」』').endswith((".", "!", "?", "。", "！", "？"))


def _candidate_spans(
        spans: list[_Span | None], minimum: float, preferred: float, maximum: float,
) -> dict[str, list[tuple[float, int, int]]]:
    candidates: dict[str, list[tuple[float, int, int]]] = defaultdict(list)
    for start, first in enumerate(spans):
        if first is None:
            continue
        before = spans[start - 1] if start else None
        start_penalty = 0.25 if before is not None and before.role_id == first.role_id and not _ends_sentence(before.phrase.text) else 0.0
        previous = first
        gap = 0.0
        for end in range(start, min(start + _MAX_LEAVES_PER_SAMPLE, len(spans))):
            current = spans[end]
            if current is None or current.role_id != first.role_id or current.section != first.section:
                break
            if end > start:
                pause = current.phrase.time_start - previous.phrase.time_end
                if current.blocked_before or previous.end_token != current.first_token or pause > _MAX_JOIN_GAP:
                    break
                gap += max(0.0, pause)
            duration = current.phrase.time_end - first.phrase.time_start
            if duration > maximum + _TIME_EPSILON:
                break
            if duration >= minimum:
                score = abs(duration - preferred) + gap + start_penalty + (0.0 if _ends_sentence(current.phrase.text) else 0.35)
                candidates[first.role_id].append((score, start, end))
            previous = current
    return candidates


def _length_penalty(duration_score: float) -> float:
    return min(1.5, duration_score * 0.25)


def _probe_pool(
        spans: list[_Span | None], options: list[tuple[float, int, int]], context: SeriesDeliveryContext,
        minimum: float, maximum: float,
) -> tuple[list[tuple[float, int, int]], list[tuple[float, int, int]]]:
    """Keep candidates at different places in the recording and different lengths."""
    if len(options) <= _MAX_CHECKS_PER_ROLE:
        return options, []
    # A supporting character can speak in two short scenes separated by hours.
    # Spread the probes over this role's speaking opportunities.
    starts = sorted({start for _, start, _ in options})
    time_buckets = {start: i * _PROBE_TIME_BUCKETS // len(starts) for i, start in enumerate(starts)}
    buckets: dict[tuple[int, int], list[tuple[float, tuple[float, int, int]]]] = defaultdict(list)
    for option in options:
        score, a, b = option
        first, last = spans[a], spans[b]
        assert first is not None and last is not None
        seconds = last.phrase.time_end - first.phrase.time_start
        time_bucket = time_buckets[a]
        length_bucket = min(_PROBE_LENGTH_BUCKETS - 1, int((seconds - minimum) / (maximum - minimum) * _PROBE_LENGTH_BUCKETS))
        ranked = (_length_penalty(score) + context.penalty(first.first_line, last.last_line), option)
        bucket = buckets[time_bucket, length_bucket]
        bucket.append(ranked)
    for bucket in buckets.values():
        bucket.sort()
    primary = [items[0][1] for items in buckets.values()]
    backups = []
    for rank in range(1, max(map(len, buckets.values()))):
        backups.extend(option for _, option in sorted(items[rank] for items in buckets.values() if len(items) > rank))
        if len(primary) + len(backups) >= _MAX_CHECKS_PER_ROLE:
            break
    return primary, backups[:_MAX_CHECKS_PER_ROLE - len(primary)]


@dataclass(frozen=True)
class _MeasuredClip:
    length_penalty: float
    sample: SeriesSample
    context: SeriesDeliveryEvidence
    features: SeriesDeliveryFeatures


def _measure_clip(
        decoder: AudioDecoder, spans: list[_Span | None], option: tuple[float, int, int],
        context: SeriesDeliveryContext, session: BookSession, source: SeriesSource, identity: _SourceIdentity,
) -> _MeasuredClip | None:
    score, a, b = option
    first, last = spans[a], spans[b]
    assert first is not None and last is not None
    start, end = first.phrase.time_start, last.phrase.time_end
    waveform = _read_sample(decoder, start, end)
    if not _is_usable_audio(waveform):
        return None
    transcript = " ".join(word for span in spans[a:b + 1] if span is not None for word in span.phrase.text.split())
    sample = SeriesSample(
        first.role_id, start, end, transcript, source.line_offset + first.first_line + 1,
        source.line_offset + last.last_line + 1, session.book.sections[first.section].title, identity,
    )
    evidence = context.assess(first.first_line, last.last_line)
    return _MeasuredClip(_length_penalty(score), sample, evidence, measure_series_delivery(waveform, _SAMPLE_RATE, transcript))


def _locally_ranked_clips(measured: list[_MeasuredClip]) -> list[SeriesSample]:
    ratings = rank_series_delivery([item.features for item in measured], [item.context for item in measured])
    return sorted((replace(
        item.sample, delivery_reason=rating.reason, delivery_cautions=rating.cautions,
        delivery_rank=rating.penalty + item.length_penalty, auto_save=not rating.strongly_unusual,
    ) for item, rating in zip(measured, ratings, strict=True)), key=lambda sample: (
        not sample.auto_save, sample.delivery_rank, sample.start, sample.end,
    ))


def _distinct_clips(ranked: Sequence[SeriesSample], limit: int) -> list[SeriesSample]:
    selected = []
    for sample in ranked:
        if any(sample.start + _TIME_EPSILON < prior.end and sample.end > prior.start + _TIME_EPSILON for prior in selected):
            continue
        selected.append(sample)
        if len(selected) == limit:
            break
    return selected


def _review_shortlist(ranked: list[SeriesSample]) -> tuple[SeriesSample, ...]:
    # Leave room for shorter readings of the same passage. The reviewer can
    # prefer one before the final non-overlap filter chooses distinct clips.
    selected = _distinct_clips(ranked, _MAX_REVIEW_SAMPLES_PER_ROLE)
    texts = {sample.transcript for sample in selected}
    for sample in ranked:
        if len(selected) >= _MAX_REVIEW_SAMPLES_PER_ROLE:
            break
        if sample.transcript not in texts:
            selected.append(sample)
            texts.add(sample.transcript)
    return tuple(selected)


def _review_id(sample: SeriesSample) -> str:
    identity = (sample.role_id, sample.start, sample.end, sample.transcript, sample.delivery_reason, sample.delivery_cautions)
    return blake2s(repr(identity).encode("utf-8"), digest_size=10).hexdigest()


def series_sample_review_candidates(
        session: BookSession, shortlist: Mapping[str, Sequence[SeriesSample]], *, line_offset: int = 0,
) -> tuple[SeriesReviewCandidate, ...]:
    """Give the delivery reviewer text and acoustic summaries without sending audio."""
    from tts_audiobook_tool.web_series_review_llm import SeriesReviewCandidate

    context = SeriesDeliveryContext(session)
    candidates = []
    for role, options in shortlist.items():
        character = session.roster.get(role) if session.roster else None
        speaker = character.name if character and character.name else ("Narrator" if role == "NARRATOR" else role)
        is_narrator = character.is_narrator if character is not None else role == "NARRATOR"
        for sample in options:
            before, after = context.surrounding_text(sample.first_line - line_offset - 1, sample.last_line - line_offset - 1)
            if session.book.text_source_kind == "audio_transcript":
                # Include neighbouring transcript regardless of its preliminary role.
                groups = session.book.flat_phrase_groups
                a, b = sample.first_line - line_offset - 1, sample.last_line - line_offset
                before = " ".join(g.text.strip() for g in groups[max(0, a - 4):a])
                after = " ".join(g.text.strip() for g in groups[b:b + 4])
            evidence = " ".join(filter(None, (sample.delivery_reason, *sample.delivery_cautions)))
            candidates.append(SeriesReviewCandidate(
                _review_id(sample), speaker, sample.transcript, before, after, acoustic_evidence=evidence, role_id=role,
                is_narrator=is_narrator, transcript_only=session.book.text_source_kind == "audio_transcript",
            ))
    return tuple(candidates)


def _assemble_reference(parts: Sequence[SeriesSample]) -> SeriesSample:
    parts = tuple(sorted(parts, key=lambda part: part.start))
    if len(parts) == 1:
        return parts[0]
    return replace(parts[0], parts=parts, transcript=" ".join(p.transcript.strip() for p in parts),
                   review_speaker_reason="Every passage was separately verified as this role.",
                   review_verdict=("ordinary" if all(p.review_verdict == "ordinary" for p in parts) else "mildly_expressive"),
                   review_reason="Each passage passed delivery review before joining.",
                   delivery_rank=max(p.delivery_rank for p in parts),
                   delivery_cautions=tuple(dict.fromkeys(c for p in parts for c in p.delivery_cautions)))


def _select_references(options: list[SeriesSample], minimum: float, maximum: float) -> tuple[SeriesSample, ...]:
    """Pack up to three independent references from a bounded review pool."""
    options = sorted(options, key=lambda p: (
        p.duration + _TIME_EPSILON < minimum, p.review_verdict != "ordinary", p.delivery_rank, p.start,
    ))
    options = options[:_MAX_REVIEW_SAMPLES_PER_ROLE]
    count = len(options)
    conflicts = []
    texts = [" ".join(_tokenize(s.transcript)) for s in options]
    for index, part in enumerate(options):
        conflicts.append(sum(1 << j for j, other in enumerate(options)
                             if texts[index] == texts[j] or (part.start < other.end and part.end > other.start)))

    # A plan never needs more short passages once the speech minimum is met.
    # Keeping a plan for each feasible combination allows a slightly shorter
    # first choice when it is the only way to get three separate references.
    plans = []
    def enumerate_plans(start, indices, speech, occupied, forbidden):
        if speech + _TIME_EPSILON >= minimum:
            key = (len(indices), sum(options[i].review_verdict != "ordinary" for i in indices),
                   sum(options[i].delivery_rank for i in indices) / len(indices),
                   abs(speech - _PREFERRED_SECONDS), indices)
            plans.append((key, indices, occupied, forbidden))
            return
        for i in range(start, count):
            if forbidden & (1 << i):
                continue
            total = speech + options[i].duration
            if total + len(indices) * _SPLICE_PAUSE > maximum + _TIME_EPSILON:
                continue
            enumerate_plans(i + 1, indices + (i,), total, occupied | (1 << i), forbidden | conflicts[i])
    enumerate_plans(0, (), 0.0, 0, 0)
    if not plans:
        return ()
    plans.sort()
    fewest_parts = min(len(indices) for _, indices, _, _ in plans)
    by_first = [[] for _ in options]
    for number, (_, indices, _, _) in enumerate(plans):
        by_first[indices[0]].append(number)

    @lru_cache(maxsize=None)
    def choose(available, needed):
        needed = min(needed, available.bit_count() // fewest_parts)
        if not needed:
            return ()
        first = (available & -available).bit_length() - 1
        best = ()
        for number in by_first[first]:
            _, _, used, excluded = plans[number]
            if used & available != used:
                continue
            selection = (number,) + choose(available & ~excluded, needed - 1)
            if len(selection) > len(best):
                best = selection
                if len(best) == needed:
                    return best
        skipped = choose(available & ~(1 << first), needed)
        return skipped if len(skipped) > len(best) or (len(skipped) == len(best) and sorted(skipped) < sorted(best)) else best

    selected = sorted(choose((1 << count) - 1, _MAX_SAMPLES_PER_ROLE))
    return tuple(_assemble_reference([options[i] for i in plans[number][1]]) for number in selected)


def rank_series_sample_reviews(
        shortlist: Mapping[str, Sequence[SeriesSample]], judgments: Mapping[str, SeriesDeliveryJudgment], *, model_id: str = "",
) -> dict[str, tuple[SeriesSample, ...]]:
    """Only publish full-length references whose constituent speakers and deliveries were checked."""
    minimum, maximum = reference_duration_limits(model_id)
    result = {}
    for role, options in shortlist.items():
        reviewed = []
        for sample in options:
            judgment = judgments.get(_review_id(sample))
            if (sample.role_id != role or not sample.auto_save or judgment is None or judgment.speaker_fit != "single_speaker"
                    or judgment.verdict not in {"ordinary", "mildly_expressive"}):
                continue
            reviewed.append(replace(sample, review_speaker_fit=judgment.speaker_fit, review_speaker_reason=judgment.speaker_reason,
                                    review_verdict=judgment.verdict, review_reason=judgment.reason))
        selected = _select_references(reviewed, minimum, maximum)
        if selected:
            result[role] = selected
    return result


def _read_sample(decoder: AudioDecoder, start: float, end: float) -> np.ndarray:
    data = decoder.read(start, end - start)
    expected_samples = round((end - start) * decoder.sample_rate)
    if len(data) < expected_samples - round(0.015 * decoder.sample_rate):
        raise WebSeriesSampleError("The audiobook ends before the selected reference clip is complete.")
    return data[:expected_samples]


def _is_usable_audio(data: np.ndarray) -> bool:
    frame = _SAMPLE_RATE // 20
    windows = data[:len(data) // frame * frame].reshape(-1, frame)
    if not len(windows) or not np.isfinite(data).all() or np.mean(np.abs(data) >= 0.999) > 0.02:
        return False
    rms = np.sqrt(np.mean(np.square(windows), axis=1))
    active = np.flatnonzero(rms > max(0.001, float(np.max(rms)) * 0.04))
    return (len(active) >= 0.45 * len(windows)
            and active[0] < 18 and len(windows) - active[-1] <= 23
            and np.max(np.diff(active), initial=0) <= 24)


def find_series_samples(
        session: BookSession, path: str | SeriesSource | None, *, upload_root: str | Path, model_id: str = "",
        for_review: bool = False, cancel_event: Event | None = None, on_progress: Callable[[str, float], None] | None = None,
) -> dict[str, tuple[SeriesSample, ...]]:
    """Discover contiguous source passages; only rank_series_sample_reviews publishes finished references."""
    minimum_reference, maximum = reference_duration_limits(model_id)
    minimum_piece = min(1.8, maximum * 0.5)
    preferred = min(_PREFERRED_SECONDS, maximum * 0.95)
    if session.roster is None or not session.book.flat_phrase_groups:
        raise WebSeriesSampleError("Open the analyzed Book 1 project first.")
    identity = _source_identity(path, upload_root)
    source = path if isinstance(path, SeriesSource) else SeriesSource(identity[0], None, identity)
    metadata = _read_metadata(source)
    if metadata is None:
        raise WebSeriesSampleError("The audiobook has no readable synchronized text.")

    result: dict[str, tuple[SeriesSample, ...]] = {}
    try:
        with AudioDecoder(str(source.path), sample_rate=_SAMPLE_RATE, channels=1) as decoder:
            duration = decoder.duration
            if duration is None or not isfinite(duration) or duration <= 0:
                raise WebSeriesSampleError("The audiobook’s audio duration could not be determined.")
            spans = _aligned_spans(session, metadata, duration, prepared_locally=source.metadata_path is not None,
                                   blocked_joins=source.blocked_joins, transcript_only=source.transcript_only)
            delivery_context = SeriesDeliveryContext(session)
            candidates = _candidate_spans(spans, minimum_piece, preferred, maximum)
            for index, (role, options) in enumerate(candidates.items()):
                if on_progress is not None:
                    on_progress("Comparing delivery across the recording…", index / len(candidates))
                primary, backups = _probe_pool(spans, options, delivery_context, minimum_piece, maximum)
                measured = []
                probes = [*sorted(primary, key=lambda item: (item[1], item[2])), *backups][:_MAX_CHECKS_PER_ROLE]
                for option in probes:
                    if cancel_event is not None and cancel_event.is_set():
                        raise WebSeriesSampleError("Stopped.")
                    clip = _measure_clip(decoder, spans, option, delivery_context, session, source, identity)
                    if clip is not None:
                        measured.append(clip)
                if measured:
                    ranked = _locally_ranked_clips(measured)
                    if for_review:
                        result[role] = _review_shortlist(ranked)
                    else:
                        legal = [sample for sample in ranked if sample.duration + _TIME_EPSILON >= minimum_reference]
                        if legal:
                            result[role] = tuple(_distinct_clips(legal, _MAX_SAMPLES_PER_ROLE))
    except AudioDecodeError as error:
        raise WebSeriesSampleError("The audiobook’s audio could not be decoded.") from error
    if _source_identity(path, upload_root) != identity:
        raise WebSeriesSampleError("The audiobook changed during analysis. Find reference clips again.")
    return result


def _extract_waveform(decoder: AudioDecoder, sample: SeriesSample) -> np.ndarray:
    if not sample.parts:
        return _read_sample(decoder, sample.start, sample.end)
    chunks = []
    for part in sample.parts:
        audio = _read_sample(decoder, part.start, part.end).copy()
        # Fade 5 ms at splice boundaries to avoid a discontinuity on a voiced frame.
        fade = min(round(0.005 * decoder.sample_rate), len(audio) // 2)
        if fade:
            envelope = np.linspace(0, 1, fade, dtype=audio.dtype).reshape((-1,) + (1,) * (audio.ndim - 1))
            audio[:fade] *= envelope
            audio[-fade:] *= envelope[::-1]
        if chunks:
            chunks.append(np.zeros((round(_SPLICE_PAUSE * decoder.sample_rate), *audio.shape[1:]), dtype=audio.dtype))
        chunks.append(audio)
    return np.concatenate(chunks)


def extract_series_sample(
        path: str | SeriesSource | None, sample: SeriesSample, output_dir: Path, *, upload_root: str | Path,
) -> Path:
    """Write the selected ABR time range as a new canonical mono PCM WAV."""
    return extract_series_samples(path, (sample,), output_dir, upload_root=upload_root)[0]


def extract_series_samples(
        path: str | SeriesSource | None, samples: Sequence[SeriesSample], output_dir: Path, *, upload_root: str | Path,
) -> tuple[Path, ...]:
    """Extract bounded ranges with one decoder and return WAVs in selection order."""
    samples = tuple(samples)
    if not samples:
        return ()
    identity = _source_identity(path, upload_root)
    for sample in samples:
        if not isinstance(sample, SeriesSample) or not isinstance(sample.role_id, str) or not sample.role_id.strip():
            raise WebSeriesSampleError("Choose a valid reference clip.")
        if sample._source_identity != identity:
            raise WebSeriesSampleError("The audiobook changed after analysis. Find reference clips again.")
        try:
            valid = (isfinite(sample.start) and isfinite(sample.end) and 0 <= sample.start < sample.end
                     and _REFERENCE_FLOOR - _TIME_EPSILON <= sample.duration <= _MAX_SECONDS + _TIME_EPSILON)
        except (TypeError, ValueError, OverflowError):
            valid = False
        if sample.parts:
            valid = valid and all(
                part._source_identity == identity and part.role_id == sample.role_id and not part.parts
                and isfinite(part.start) and isfinite(part.end) and 0 <= part.start < part.end
                and (i == 0 or part.start >= sample.parts[i - 1].end)
                and part.review_speaker_fit == "single_speaker" and part.auto_save
                for i, part in enumerate(sample.parts)
            ) and sum(part.duration for part in sample.parts) >= _REFERENCE_FLOOR - _TIME_EPSILON
        if not valid:
            raise WebSeriesSampleError("The selected reference clip has invalid timings.")

    outputs: dict[int, Path] = {}
    completed = False
    try:
        with AudioDecoder(str(identity[0]), sample_rate=_SAMPLE_RATE, channels=1) as decoder:
            for index, sample in sorted(enumerate(samples), key=lambda entry: entry[1].start):
                data = _extract_waveform(decoder, sample)
                separator_frames = (len(sample.source_parts) - 1) * round(_SPLICE_PAUSE * decoder.sample_rate)
                if len(data) - separator_frames < round(_REFERENCE_FLOOR * decoder.sample_rate):
                    raise WebSeriesSampleError("The decoded speech is too short for a series reference.")
                with NamedTemporaryFile(prefix="reference-", suffix=".wav", dir=output_dir, delete=False) as file:
                    outputs[index] = Path(file.name)
                soundfile.write(outputs[index], data, _SAMPLE_RATE, format="WAV", subtype="PCM_16")
        if _source_identity(path, upload_root) != identity:
            raise WebSeriesSampleError("The audiobook changed during extraction. Find reference clips again.")
        ordered = tuple(outputs[index] for index in range(len(samples)))
        completed = True
        return ordered
    except (AudioDecodeError, OSError, RuntimeError) as error:
        raise WebSeriesSampleError("Could not extract the selected reference clip.") from error
    finally:
        if not completed:
            for output in outputs.values():
                with suppress(OSError):
                    output.unlink(missing_ok=True)
