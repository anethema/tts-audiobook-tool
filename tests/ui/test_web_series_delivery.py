from __future__ import annotations

import numpy as np
import pytest

from tts_audiobook_tool.app_types import Book, BookSection
from tts_audiobook_tool.app_types.delivery_cue import DeliveryCue
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.speaker_assign.attribution import AttributionsFile, RangeAttribution, UtteranceAttribution
from tts_audiobook_tool.speaker_assign.roster import Roster, RosterCharacter
from tts_audiobook_tool.speaker_assign.utterance_util import UtteranceUtil
from tts_audiobook_tool.web_backend import BookSession
from tts_audiobook_tool.web_series_delivery import (
    SeriesDeliveryContext, SeriesDeliveryEvidence, measure_series_delivery, rank_series_delivery,
)


RATE = 24000


def _context(chapters, utterances):
    book = Book([BookSection([PhraseGroup([Phrase(text, Reason.SENTENCE)], is_dialog=is_quote)
                              for text, is_quote in chapter]) for chapter in chapters])
    roster = Roster((RosterCharacter("MIRA", "Mira Vale"), RosterCharacter("TOM", "Tom Reed"),
                     RosterCharacter("ELLE", "Elle Finch", is_narrator=True)))
    end = len(book.flat_phrase_groups)
    ranged = RangeAttribution(0, end, UtteranceUtil.range_text_hash(book, 0, end), tuple(utterances))
    return SeriesDeliveryContext(BookSession(book, "", roster=roster, attributions=AttributionsFile((ranged,))))


@pytest.mark.parametrize("before, quote, after, caution", [
    ("", "“GET BACK INSIDE!”", "Mira screamed, then ran.", "shouting"),
    ("Mira whispered,", "“Nothing has changed.”", "", "whispering"),
    ("", "“It is part of the tale,”", "sang Mira under the stairs.", "singing"),
    ("", "“The cat left without us,”", "Mira said tearfully.", "crying"),
    ("", "“May I have some more,”", "Mira mimicked an actor on stage.", "imitating"),
    ("", "“Please come over here,”", "Mira said very loudly.", "shouting"),
])
def test_only_linked_tags_flag_atypical_performance(before, quote, after, caution):
    context = _context([[(before, False), (quote, True), (after, False)]], [UtteranceAttribution((1,), "MIRA")])
    evidence = context.assess(1, 1)
    assert evidence.penalty >= 3
    assert caution in evidence.cautions[0]
    assert context.penalty(0, 0) == 0
    assert context.penalty(2, 2) == 0


@pytest.mark.parametrize("before, quote, after", [
    ("", "“Why was he shouting?”", "Mira asked. Then Tom yelled.",),
    ("", "“I heard him singing outside,”", "Tom screamed from the platform.",),
    ("", "“I have nothing to add.”", "Mira shouted at the television.",),
    ("I had whispered to Tom earlier.", "“Try the eastern path,”", "Mira said.",),
    ("I shouted,", "“The coast looks clear,”", "",),
    ("", "“A good start,”", "Mira's neighbor howled into the wind.",),
])
def test_ordinary_dialogue_is_not_penalized_for_mentions_or_other_actors(before, quote, after):
    context = _context([[(before, False), (quote, True), (after, False)]], [UtteranceAttribution((1,), "MIRA")])
    assert context.assess(1, 1) == SeriesDeliveryEvidence()


def test_delivery_cues_and_boundaries_do_not_leak_to_other_lines():
    context = _context([
        [("“Do not tell him yet, ", True), ("it is still a surprise,”", True), ("Mira said.", False),
         ("Tom shouted,", False)],
        [("“The parade can wait,”", True), ("Tom said.", False)],
    ], [
        UtteranceAttribution((0, 1), "MIRA", delivery=DeliveryCue("Controlled and without shouting", before="sobs")),
        UtteranceAttribution((4,), "TOM"),
    ])
    assert context.penalty(0, 0) >= 3
    assert context.penalty(1, 1) == 0
    assert context.penalty(4, 4) == 0
    assert context.surrounding_text(4, 4) == ("", "Tom said.")


def test_a_murmured_line_remains_eligible_when_other_takes_are_scarce():
    context = _context([[("“It was nearly dark,”", True), ("Mira murmured.", False)]],
                       [UtteranceAttribution((0,), "MIRA")])
    evidence = context.assess(0, 0)
    assert 0 < evidence.penalty < 3
    only, = rank_series_delivery([_take(3, 130)], [evidence])
    assert not only.strongly_unusual
    assert "muted speech" in only.cautions[0]


def _voiced(seconds, min_hz, max_hz=None, amplitude=0.15):
    time = np.arange(round(seconds * RATE)) / RATE
    frequency = np.full_like(time, min_hz) if max_hz is None else np.linspace(min_hz, max_hz, len(time))
    phase = np.cumsum(frequency) * (2 * np.pi / RATE)
    envelope = (0.9 + 0.1 * np.sin(2 * np.pi * 2.3 * time)) * amplitude
    return envelope * (0.8 * np.sin(phase) + 0.2 * np.sin(2 * phase))


def _take(seconds, pitch, top=None, amplitude=0.15, pace=2.5):
    transcript = "here " * round(seconds * pace)
    return measure_series_delivery(_voiced(seconds, pitch, top, amplitude), RATE, transcript)


def test_within_role_comparison_prefers_neutral_clips_and_a_shorter_ordinary_take():
    quiet_short = _take(4, 115)
    quiet_long = _take(17, 118)
    dramatic_long = _take(17, 180, 330, amplitude=0.28, pace=4.8)
    assert quiet_short.pitch_center is not None
    assert 2 ** (quiet_short.pitch_center / 12) == pytest.approx(115, abs=2)
    assert dramatic_long.pitch_spread > quiet_short.pitch_spread + 7
    ratings = rank_series_delivery([quiet_short, quiet_long, dramatic_long], [SeriesDeliveryEvidence()] * 3)
    assert ratings[0].penalty < ratings[2].penalty
    assert ratings[1].penalty < ratings[2].penalty
    assert ratings[2].strongly_unusual
    assert ratings[2].cautions


def test_absolute_pitch_is_not_a_penalty_and_clear_context_survives_a_sparse_role():
    high = [_take(4, pitch) for pitch in (310, 320, 330)]
    assert max(rating.penalty for rating in rank_series_delivery(high, [SeriesDeliveryEvidence()] * 3)) == 0

    only_ordinary, = rank_series_delivery([high[0]], [SeriesDeliveryEvidence()])
    assert not only_ordinary.strongly_unusual
    reviewed, = rank_series_delivery([high[0]], [SeriesDeliveryEvidence(5, ("Dialogue tag indicates whispering.",))])
    assert reviewed.strongly_unusual
    assert reviewed.reason == "Dialogue tag indicates whispering."


def test_pace_is_compared_with_other_takes_even_when_pitch_and_energy_match():
    slow = _take(5, 120, pace=2.5)
    usual = _take(5, 120, pace=2.7)
    rushed = _take(5, 120, pace=6.8)
    ratings = rank_series_delivery([slow, usual, rushed], [SeriesDeliveryEvidence()] * 3)
    assert ratings[2].penalty > ratings[0].penalty + 1.5
    assert "Speaking pace" in ratings[2].reason


def test_unreliably_voiced_audio_does_not_receive_a_pitch_estimate():
    random = np.random.default_rng(17)
    noise = random.normal(0, 0.06, size=3 * RATE)
    features = measure_series_delivery(noise, RATE, "This material has no reliable vocal pitch.")
    assert features.pitch_center is None
    assert features.pitch_spread is None
    assert features.voiced_fraction is not None and features.voiced_fraction < 0.2
    silence = measure_series_delivery(np.zeros(3 * RATE), RATE, "No detected speech.")
    assert silence.pitch_center is None
    assert silence.level_center is None
