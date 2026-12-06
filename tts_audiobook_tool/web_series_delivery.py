"""Rank a character's reference clips for ordinary speaking delivery."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd, log
import re
from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import resample_poly

if TYPE_CHECKING:
    from tts_audiobook_tool.web_backend import BookSession


_STRONG_PENALTY = 3.0
_NEUTRAL_CONTEXT_LIMIT = 0.65
_PITCH_RATE = 6000
_MIN_PITCH_HZ = 50
_MAX_PITCH_HZ = 600
_FRAME_SECONDS = 0.060
_FRAME_STEP_SECONDS = 0.035
_PITCH_DIFFERENCE_LIMIT = 0.18
_CONTEXT_CHARS = 240

_DELIVERY_WORDS = (
    ("shouting", 5.0, r"shout(?:ed|ing|s)?|yell(?:ed|ing|s)?|scream(?:ed|ing|s)?|shriek(?:ed|ing|s)?|"
                      r"bellow(?:ed|ing|s)?|roar(?:ed|ing|s)?|screech(?:ed|ing|es)?|holler(?:ed|ing|s)?|"
                      r"thunder(?:ed|ing|s)?|loudly|raised voice|at the top of (?:his|her|their) lungs"),
    ("whispering", 5.0, r"whisper(?:ed|ing|s)?|hushed|barely audible"),
    ("muted speech", 2.3, r"murmur(?:ed|ing|s)?|mutter(?:ed|ing|s)?|mumble(?:d|s)?|"
                           r"mumbling|under (?:his|her|their) breath"),
    ("calling out", 2.5, r"call(?:ed|ing|s)? out"),
    ("singing", 5.5, r"(?:sang|sung|sing(?:s|ing)?)|chant(?:ed|ing|s)?|croon(?:ed|ing|s)?|"
                     r"hum(?:med|ming|s)?|sing.?song"),
    ("crying", 4.6, r"sob(?:bed|bing|s)?|wail(?:ed|ing|s)?|weep(?:ing|s)?|wept|"
                    r"whimper(?:ed|ing|s)?|through (?:his |her |their )?tears|"
                    r"while crying|crying|tearfully"),
    ("imitating another voice", 5.5, r"imitat(?:e|ed|es|ing|ion)|impersonat(?:e|ed|es|ing|ion)|"
                                    r"mimic(?:ked|king|s)?|put(?:ting)? on (?:a|an|his|her|their) (?:\w+ )?voice|"
                                    r"(?:fake|affected|exaggerated) (?:voice|accent)"),
    ("a strained voice", 3.4, r"gasp(?:ed|ing|s)?|chok(?:e|ed|es|ing)|stammer(?:ed|ing|s)?|"
                            r"stutter(?:ed|ing|s)?|hiss(?:ed|ing|es)?|snarl(?:ed|ing|s)?|"
                            r"bark(?:ed|ing|s)?|croak(?:ed|ing|s)?|squeal(?:ed|ing|s)?|"
                            r"voice (?:crack(?:s|ed|ing)?|break(?:s|ing)?|broke)"),
    ("strong emotion", 3.2, r"furiously|hysterically|panick(?:ed|ing)|terrified|"
                             r"desperately|in (?:a panic|terror|a rage)|shaking with (?:rage|fear)|"
                             r"laugh(?:ed|ing|s)?|cackl(?:e|ed|es|ing)|gigg(?:le|led|les|ling)"),
)
_DIRECTION_PATTERNS = tuple((label, weight, re.compile(rf"\b(?:{words})\b", re.IGNORECASE))
                            for label, weight, words in _DELIVERY_WORDS)
_DIRECTION_NEGATION = re.compile(r"\b(?:no|not|never|without|avoid(?:ing)?|rather than)\s+(?:\w+\s+){0,2}$", re.I)
_EVENTS = {"sobs": 4.8, "whimpers": 4.2, "gasps": 3.4, "laughs": 2.2, "giggles": 2.2, "groans": 2.0,
           "chuckles": 1.4, "coughs": 1.3, "sighs": 1.0, "clears throat": 1.0}

_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_NAME_PREFIXES = frozenset({"a", "an", "the", "sir", "lady", "lord", "dr", "mr", "mrs", "ms", "miss", "captain"})
_PRONOUNS = ("he", "she", "they")
_CLOSING_QUOTES = '"”’»」』'
_TAG_STYLE = (
    r"(?:(?:very|quite|extremely|incredibly)\s+)?(?:loudly|furiously|hysterically|desperately|tearfully)|"
    r"under (?:his|her|their) breath|in a (?:loud|raised) voice|"
    r"in (?:a (?:hushed )?whisper|a rage|a panic|terror)|(?:while |through )?(?:crying|sobbing)|"
    r"through (?:his |her |their )?tears|at the top of (?:his|her|their) lungs"
)
_TAG_ACTION = (
    r"scream(?:ed|s)|shout(?:ed|s)|yell(?:ed|s)|shriek(?:ed|s)|bellow(?:ed|s)|roar(?:ed|s)|screech(?:ed|es)|"
    r"holler(?:ed|s)|thunder(?:ed|s)|whisper(?:ed|s)|murmur(?:ed|s)|mutter(?:ed|s)|mumbl(?:ed|es)|"
    r"sang|sings|chant(?:ed|s)|croon(?:ed|s)|hum(?:med|s)|sob(?:bed|s)|wail(?:ed|s)|wept|weeps|"
    r"whimper(?:ed|s)|gasp(?:ed|s)|chok(?:ed|es)|stammer(?:ed|s)|stutter(?:ed|s)|hiss(?:ed|es)|"
    r"snarl(?:ed|s)|bark(?:ed|s)|croak(?:ed|s)|squeal(?:ed|s)|laugh(?:ed|s)|giggl(?:ed|es)|"
    r"cackl(?:ed|es)|call(?:ed|s) out|imitat(?:ed|es)|impersonat(?:ed|es)|mimic(?:ked|s)"
)
_SPEECH_VERB = r"said|says|asked|asks|answered|answers|replied|replies|responded|responds|added|adds|spoke|speaks"


@dataclass(frozen=True)
class SeriesDeliveryEvidence:
    penalty: float = 0.0
    cautions: tuple[str, ...] = ()


@dataclass(frozen=True)
class SeriesDeliveryFeatures:
    log_words_per_second: float | None = None
    pitch_center: float | None = None
    pitch_spread: float | None = None
    level_center: float | None = None
    level_spread: float | None = None
    voiced_fraction: float | None = None


@dataclass(frozen=True)
class SeriesDeliveryRating:
    penalty: float
    reason: str
    cautions: tuple[str, ...] = ()

    @property
    def strongly_unusual(self) -> bool:
        return self.penalty >= _STRONG_PENALTY


def _combine(evidence: Sequence[SeriesDeliveryEvidence]) -> SeriesDeliveryEvidence:
    ranked = sorted(evidence, key=lambda item: -item.penalty)
    return SeriesDeliveryEvidence(ranked[0].penalty if ranked else 0.0, tuple(dict.fromkeys(
        caution for item in ranked for caution in item.cautions
    )))


def _direction_evidence(text: str, label: str) -> SeriesDeliveryEvidence:
    hits = []
    for category, weight, pattern in _DIRECTION_PATTERNS:
        for match in pattern.finditer(text):
            if not _DIRECTION_NEGATION.search(text[max(0, match.start() - 35):match.start()]):
                hits.append(SeriesDeliveryEvidence(weight, (f"{label} indicates {category}.",)))
                break
    return _combine(hits)


def _quote_evidence(text: str) -> SeriesDeliveryEvidence:
    words = [word for word in _WORD.findall(text) if any(character.isalpha() for character in word)]
    if len(words) >= 3 and sum(word.isupper() for word in words) >= 0.8 * len(words):
        return SeriesDeliveryEvidence(0.8, ("Most of the quotation is in capitals.",))
    if re.search(r"[!?！？]{2,}", text) or text.count("!") + text.count("！") >= 3:
        return SeriesDeliveryEvidence(0.45, ("The quotation uses emphatic punctuation.",))
    return SeriesDeliveryEvidence(0.12 if "!" in text or "！" in text else 0.0)


def _tag_patterns(names: Sequence[str], *, first_person: bool) -> tuple[re.Pattern, re.Pattern]:
    narrator_pronouns = ("I", "we") if first_person else ()
    actors = (*names, *_PRONOUNS, *narrator_pronouns)
    actor = "(?:" + "|".join(re.escape(name) for name in actors) + ")"
    direct = rf"{actor}\s+(?:(?:{_TAG_STYLE})\s+)?(?:{_TAG_ACTION}|{_SPEECH_VERB})\b(?:\s+(?:{_TAG_STYLE}))?"
    inverted = rf"(?:{_TAG_ACTION}|{_SPEECH_VERB})\s+{actor}\b(?:\s+(?:{_TAG_STYLE}))?"
    clause = rf"(?P<tag>{direct}|{inverted})"
    return (
        re.compile(rf"(?:^|(?<=[.!?,;:—])\s+){clause}\s*[,—:]\s*$", re.I),
        re.compile(rf"^[,\s—–-]*{clause}", re.I),
    )


def _speaker_names(session: BookSession) -> dict[str, tuple[str, ...]]:
    if session.roster is None:
        return {}
    owners = defaultdict(set)
    for character in session.roster.characters:
        for name in (character.name, *character.aliases):
            name = " ".join(name.casefold().split())
            if not name:
                continue
            owners[name].add(character.id)
            first = name.split()[0]
            if len(first) > 1 and first.rstrip(".") not in _NAME_PREFIXES and first.isalpha():
                owners[first].add(character.id)
    by_role = defaultdict(list)
    for name, speaker_ids in owners.items():
        if len(speaker_ids) == 1:
            by_role[next(iter(speaker_ids))].append(name)
    return {role: tuple(sorted(names, key=lambda name: (-len(name), name))) for role, names in by_role.items()}


class SeriesDeliveryContext:
    """Retain auditable delivery cues for book-local lines in an analyzed session."""

    def __init__(self, session: BookSession):
        book = session.book
        self._groups = book.flat_phrase_groups
        self._section_starts = frozenset(book.section_start_indices())
        self._line_evidence = [SeriesDeliveryEvidence()] * len(self._groups)
        names = _speaker_names(session)
        narrator = session.roster.narrator if session.roster is not None else None
        if narrator is not None:
            names.setdefault("NARRATOR", names.get(narrator.id, ()))
        narrator_roles = {"NARRATOR", narrator.id} if narrator is not None else {"NARRATOR"}
        patterns = {}
        for utterance in session.attributions.by_first_line(book).values():
            if utterance.uncertain or not all(self._groups[line].is_dialog for line in utterance.lines):
                continue
            first, last = utterance.lines[0], utterance.lines[-1]
            quote = "".join(self._groups[line].text for line in utterance.lines)
            preceding, following = self.surrounding_text(first, last)
            if utterance.speaker not in patterns:
                patterns[utterance.speaker] = _tag_patterns(
                    names.get(utterance.speaker, ()), first_person=utterance.speaker in narrator_roles,
                )
            before_tag, after_tag = patterns[utterance.speaker]
            before_match = before_tag.search(preceding)
            # A separate action sentence after a complete quotation is not a
            # linked dialogue tag. Commas/questions/exclamations can be tags.
            quote_body = quote.rstrip().rstrip(_CLOSING_QUOTES).rstrip()
            after_match = None if quote_body.endswith((".", "。")) else after_tag.match(following)
            evidence = [_quote_evidence(quote)]
            for match in (before_match, after_match):
                if match is not None:
                    evidence.append(_direction_evidence(match.group("tag"), "Dialogue tag"))
            cue = utterance.delivery
            if cue is not None:
                evidence.append(_direction_evidence(cue.direction, "Delivery cue"))
            shared = _combine(evidence)
            for line in utterance.lines:
                events = (cue.before if cue and line == first else "", cue.after if cue and line == last else "")
                line_evidence = [shared, *(
                    SeriesDeliveryEvidence(_EVENTS[event], (f"Delivery cue includes a vocal event ({event}).",))
                    for event in events if event in _EVENTS
                )]
                self._line_evidence[line] = _combine([self._line_evidence[line], *line_evidence])

    def surrounding_text(self, first_line: int, last_line: int) -> tuple[str, str]:
        """Return nearby narration without crossing another quote or a section break."""
        before = after = ""
        if first_line > 0 and first_line not in self._section_starts and not self._groups[first_line - 1].is_dialog:
            before = self._groups[first_line - 1].text.strip()[-_CONTEXT_CHARS:]
        if last_line + 1 < len(self._groups) and last_line + 1 not in self._section_starts and not self._groups[last_line + 1].is_dialog:
            after = self._groups[last_line + 1].text.strip()[:_CONTEXT_CHARS]
        return before, after

    def assess(self, first_line: int, last_line: int) -> SeriesDeliveryEvidence:
        """Return the strongest evidence within a zero-based, inclusive line range."""
        return _combine(self._line_evidence[first_line:last_line + 1])

    def penalty(self, first_line: int, last_line: int) -> float:
        return max((item.penalty for item in self._line_evidence[first_line:last_line + 1]), default=0.0)


def _pitch_semitones(frames: np.ndarray, sample_rate: int) -> np.ndarray:
    """Find clear periodic minima with a normalized YIN difference function."""
    size = frames.shape[1]
    minimum = max(2, sample_rate // _MAX_PITCH_HZ)
    maximum = min(size - 1, int(np.ceil(sample_rate / _MIN_PITCH_HZ)))
    if not len(frames) or maximum <= minimum + 1:
        return np.empty(0)
    signal = frames - frames.mean(axis=1, keepdims=True)
    fft_size = 1 << (2 * size - 1).bit_length()
    spectrum = np.fft.rfft(signal, n=fft_size, axis=1)
    autocorrelation = np.fft.irfft(np.square(np.abs(spectrum)), n=fft_size, axis=1)[:, :maximum + 1]
    energy = np.pad(np.cumsum(np.square(signal), axis=1), ((0, 0), (1, 0)))
    lags = np.arange(1, maximum + 1)
    difference = np.maximum(0, energy[:, size - lags] + energy[:, -1:] - energy[:, lags] - 2 * autocorrelation[:, 1:])
    cumulative = np.cumsum(difference, axis=1)
    normalized = np.divide(difference * lags, cumulative, out=np.ones_like(difference), where=cumulative > 0)
    center = normalized[:, minimum - 1:maximum - 1]
    local_minimum = ((center < _PITCH_DIFFERENCE_LIMIT) & (center < normalized[:, minimum - 2:maximum - 2])
                     & (center <= normalized[:, minimum:maximum]))
    delays = np.where(local_minimum, np.arange(minimum, maximum), maximum).min(axis=1)
    valid = delays < maximum
    rows = np.flatnonzero(valid)
    delays = delays[valid]
    if not len(delays):
        return np.empty(0)
    left = normalized[rows, delays - 2]
    middle = normalized[rows, delays - 1]
    right = normalized[rows, delays]
    fractional = (left - right) / (2 * (left + right - 2 * middle))
    return 12 * np.log2(sample_rate / (delays + fractional))


def measure_series_delivery(data: np.ndarray, sample_rate: int, transcript: str) -> SeriesDeliveryFeatures:
    """Measure one bounded mono clip. Missing or unreliable metrics stay unset."""
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 1 or sample_rate <= 0 or not len(data) or not np.isfinite(data).all():
        return SeriesDeliveryFeatures()
    duration = len(data) / sample_rate
    words = len(_WORD.findall(transcript))
    log_rate = log(words / duration) if words >= 4 and duration >= 1.0 else None
    analysis_rate = min(_PITCH_RATE, sample_rate)
    if sample_rate != analysis_rate:
        divisor = gcd(analysis_rate, sample_rate)
        data = resample_poly(data, analysis_rate // divisor, sample_rate // divisor)
    frame_size = round(_FRAME_SECONDS * analysis_rate)
    frame_step = max(1, round(_FRAME_STEP_SECONDS * analysis_rate))
    if frame_size < 3 or len(data) < frame_size:
        return SeriesDeliveryFeatures(log_words_per_second=log_rate)
    frames = np.lib.stride_tricks.sliding_window_view(data, frame_size)[::frame_step]
    level = 10 * np.log10(np.maximum(np.mean(np.square(frames), axis=1), 1e-12))
    active = level >= max(-55.0, float(np.percentile(level, 90)) - 25.0)
    active_count = int(active.sum())
    if active_count < 5:
        return SeriesDeliveryFeatures(log_words_per_second=log_rate)
    quiet, center, loud = np.percentile(level[active], (15, 50, 95))
    pitch = _pitch_semitones(frames[active], analysis_rate)
    voiced_fraction = len(pitch) / active_count
    pitch_center = pitch_spread = None
    if len(pitch) >= 10 and voiced_fraction >= 0.2:
        low_pitch, typical_pitch, high_pitch = np.percentile(pitch, (5, 50, 95))
        pitch_center = float(typical_pitch)
        pitch_spread = float(high_pitch - low_pitch)
    return SeriesDeliveryFeatures(log_rate, pitch_center, pitch_spread, float(center), float(loud - quiet), voiced_fraction)


# Compare only clips from the same role. Floors keep small natural variation
# and near-identical takes from exaggerating a tiny statistical deviation.
_METRICS = (
    ("log_words_per_second", 0.28, 1.0, 0, "Speaking pace differs from this role's usual clips."),
    ("pitch_center", 2.5, 1.0, 0, "Pitch differs from this role's usual clips."),
    ("pitch_spread", 2.7, 0.85, 1, "Pitch varies more than in this role's usual clips."),
    ("level_center", 6.0, 0.40, 0, "Speech level differs from this role's usual clips."),
    ("level_spread", 4.5, 0.55, 1, "Speech level varies more than in this role's usual clips."),
    ("voiced_fraction", 0.22, 0.75, -1, "Less consistent voicing than in this role's usual clips."),
)


def rank_series_delivery(
        features: Sequence[SeriesDeliveryFeatures], contexts: Sequence[SeriesDeliveryEvidence],
) -> tuple[SeriesDeliveryRating, ...]:
    """Score how representative each clip is relative to the same role's other takes."""
    if len(features) != len(contexts):
        raise ValueError("Delivery features and context must describe the same takes.")
    ordinary = [feature for feature, evidence in zip(features, contexts) if evidence.penalty <= _NEUTRAL_CONTEXT_LIMIT]
    baselines = {}
    for field, floor, weight, side, reason in _METRICS:
        values = np.asarray([value for feature in ordinary if (value := getattr(feature, field)) is not None])
        if len(values) >= 2:
            center = float(np.median(values))
            scale = max(floor, 1.4826 * float(np.median(np.abs(values - center))))
            baselines[field] = center, scale, weight, side, reason

    ratings = []
    for feature, context in zip(features, contexts):
        deviations = []
        comparable = 0
        for field, (center, scale, weight, side, reason) in baselines.items():
            value = getattr(feature, field)
            if value is not None:
                comparable += 1
                distance = (value - center) * side if side else abs(value - center)
                penalty = min(2.5, max(0.0, (distance / scale - 1.0) * weight))
                if penalty:
                    deviations.append((penalty, reason))
        acoustic = min(4.5, sum(penalty for penalty, _ in deviations))
        strongest = [reason for penalty, reason in sorted(deviations, reverse=True) if penalty >= 0.65]
        if context.penalty >= _STRONG_PENALTY and context.cautions:
            explanation = context.cautions[0]
        elif strongest:
            explanation = strongest[0]
        elif comparable:
            explanation = "Similar delivery to this role's other clips."
        else:
            explanation = "Limited comparison audio for this role."
        ratings.append(SeriesDeliveryRating(context.penalty + acoustic, explanation, (*context.cautions, *strongest[:2])))
    return tuple(ratings)
