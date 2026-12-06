from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile

from tts_audiobook_tool import web_series_samples
from tts_audiobook_tool.app_types import Book, BookSection
from tts_audiobook_tool.app_types.app_metadata import AppMetadata
from tts_audiobook_tool.app_types.delivery_cue import DeliveryCue
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.constants import ABR_VERSION
from tts_audiobook_tool.speaker_assign.attribution import AttributionsFile, RangeAttribution, UtteranceAttribution
from tts_audiobook_tool.speaker_assign.roster import Roster, RosterCharacter
from tts_audiobook_tool.speaker_assign.utterance_util import UtteranceUtil
from tts_audiobook_tool.web_backend import BookSession
from tts_audiobook_tool.web_series_review_llm import SeriesDeliveryJudgment
from tts_audiobook_tool.web_series_samples import (
    SeriesSample, WebSeriesSampleError, _match_tokens, extract_series_sample, extract_series_samples, find_series_samples,
    rank_series_sample_reviews, series_sample_review_candidates,
)


pytestmark = pytest.mark.no_ffmpeg_exe
RATE = 24000


def test_aligns_multiple_chapters_across_edits_and_recording_breaks_without_distant_matches():
    def words(label, length):
        return [f"{label}{number}" for number in range(length)]

    earlier = words("earlier", 9)
    chapter_one = words("chapter_one", 350)
    chapter_two = words("chapter_two", 470)
    chapter_three = words("chapter_three", 650)
    later = words("later", 11)
    book = [*earlier, *words("prologue", 150), *chapter_one, *words("edition_only", 110),
            *chapter_two, *chapter_three, *words("epilogue", 160), *later]
    recording = [*earlier, *chapter_one, *chapter_two, *words("recording_break", 240), *chapter_three,
                 *words("credits", 160), *later]

    matches = _match_tokens(recording, book)

    assert [book[index] for index in matches if index >= 0] == [*chapter_one, *chapter_two, *chapter_three]
    assert matches[:len(earlier)] == [-1] * len(earlier)
    assert matches[-len(later):] == [-1] * len(later)


def _group(text, *, dialog=False):
    return PhraseGroup([Phrase(text, Reason.SENTENCE)], is_dialog=dialog)


def _session(groups, attributions=(), *, title="Chapter One"):
    book = Book([BookSection(groups, title)])
    saved = RangeAttribution(0, len(groups), UtteranceUtil.range_text_hash(book, 0, len(groups)), tuple(attributions))
    roster = Roster((RosterCharacter("ADA", "Ada", is_narrator=True), RosterCharacter("ALICE", "Alice")))
    return BookSession(book, "", roster=roster, attributions=AttributionsFile((saved,)))


def _write_abr(path: Path, phrases, duration, *, break_audio=False, sections=None, silent=False):
    time = np.arange(round(duration * RATE)) / RATE
    hz = np.where((time >= 10.5) & (time < 21.2), 520, 440)
    waveform = np.zeros_like(time) if silent else 0.2 * np.sin(2 * np.pi * hz * time)
    soundfile.write(path, waveform, RATE)
    metadata = AppMetadata(phrases, "Book 1", ABR_VERSION, [], "", break_audio, {}, sections or [])
    assert AppMetadata.save_to_flac(metadata, str(path)) == ""
    return path


@pytest.fixture
def extraction_pair(tmp_path):
    groups = [
        _group("The garden path curved around the tall stone wall."),
        _group("“Please bring the keys before the old bell rings.”", dialog=True),
    ]
    session = _session(groups, (UtteranceAttribution((1,), "ALICE"),))
    path = _write_abr(tmp_path / "reading.flac", [TimedPhrase(groups[0].text, 0, 10.5),
                                                 TimedPhrase(groups[1].text, 10.5, 21.2)], 21.2)
    by_role = find_series_samples(session, str(path), upload_root=tmp_path)
    output = tmp_path / "wav"
    output.mkdir()
    return path, by_role["ADA"][0], by_role["ALICE"][0], output


def test_batch_extraction_opens_one_decoder_and_returns_paths_in_selection_order(extraction_pair, monkeypatch):
    path, early, late, output = extraction_pair
    opened = []
    reads = []

    class CountingDecoder(web_series_samples.AudioDecoder):
        def __init__(self, source, **kwargs):
            opened.append(source)
            super().__init__(source, **kwargs)

        def read(self, start, duration):
            reads.append(start)
            return super().read(start, duration)

    monkeypatch.setattr(web_series_samples, "AudioDecoder", CountingDecoder)
    results = extract_series_samples(str(path), (late, early), output, upload_root=path.parent)
    assert opened == [str(path)]
    assert reads == [early.start, late.start]
    assert set(output.iterdir()) == set(results)
    assert [soundfile.info(file).duration for file in results] == pytest.approx([late.duration, early.duration])
    assert all(soundfile.info(file).subtype == "PCM_16" and soundfile.info(file).channels == 1 for file in results)


@pytest.mark.parametrize("invalid", ["stale", "bad_time"])
def test_batch_validates_all_samples_before_opening_audio(extraction_pair, monkeypatch, invalid):
    path, early, late, output = extraction_pair
    bad = replace(late, _source_identity=None) if invalid == "stale" else replace(late, end=float("nan"))
    monkeypatch.setattr(web_series_samples, "AudioDecoder", lambda *args, **kwargs: pytest.fail("opened before validation"))
    with pytest.raises(WebSeriesSampleError, match="changed|invalid timings"):
        extract_series_samples(str(path), (early, bad), output, upload_root=path.parent)
    assert not list(output.iterdir())


def test_batch_removes_all_staged_wavs_after_a_later_write_failure(extraction_pair, monkeypatch):
    path, early, late, output = extraction_pair
    untouched = output / "existing.txt"
    untouched.write_text("unrelated", encoding="utf-8")
    written = []
    original_write = soundfile.write

    def fail_second(file, *args, **kwargs):
        original_write(file, *args, **kwargs)
        written.append(file)
        if len(written) == 2:
            raise OSError("write failed")

    monkeypatch.setattr(web_series_samples.soundfile, "write", fail_second)
    with pytest.raises(WebSeriesSampleError, match="Could not extract"):
        extract_series_samples(str(path), (early, late), output, upload_root=path.parent)
    assert len(written) == 2
    assert list(output.iterdir()) == [untouched]


def test_batch_discards_outputs_if_the_source_changes_during_extraction(extraction_pair, monkeypatch):
    path, early, late, output = extraction_pair

    class ChangingDecoder(web_series_samples.AudioDecoder):
        def __exit__(self, *args):
            super().__exit__(*args)
            with path.open("ab") as changed:
                changed.write(b"source changed")

    monkeypatch.setattr(web_series_samples, "AudioDecoder", ChangingDecoder)
    with pytest.raises(WebSeriesSampleError, match="changed during extraction"):
        extract_series_samples(str(path), (early, late), output, upload_root=path.parent)
    assert not list(output.iterdir())


def test_extracts_only_complete_timed_single_role_text_across_different_segmentation(tmp_path):
    groups = [
        _group("By the garden gate the path curved along the wall. "),
        _group("“Please bring the keys ", dialog=True),
        _group("before the old bell rings.” ", dialog=True),
        _group("Alice said quietly, standing beneath the open window. "),
        _group("“Nobody knows where the hidden staircase ends.” ", dialog=True),
        _group("“Leave the folded letter inside this wooden drawer.” ", dialog=True),
        _group("Outside, late rain streamed from the orange roof. "),
    ]
    session = _session(groups, (
        UtteranceAttribution((1, 2), "ALICE"),
        UtteranceAttribution((4,), "ALICE", uncertain=True),
        UtteranceAttribution((5,), "OTHER:unidentified female"),
    ))
    path = _write_abr(tmp_path / "reading.flac", [
        [TimedPhrase("By the garden gate", 0, 1.5), TimedPhrase("the path curved along the wall.", 1.5, 10.5)],
        TimedPhrase("“Please bring the keys before the old bell rings.”", 10.5, 21.2),
        TimedPhrase(groups[3].text + groups[4].text, 21.2, 28.5),
        TimedPhrase(groups[5].text, 28.5, 32),
        TimedPhrase(groups[6].text, 32, 45),
    ], 45)

    samples = find_series_samples(session, str(path), upload_root=tmp_path)
    assert set(samples) == {"ADA", "ALICE"}
    assert {sample.transcript for sample in samples["ADA"]} == {groups[0].text.strip(), groups[6].text.strip()}
    alice, = samples["ALICE"]
    assert (alice.first_line, alice.last_line, alice.section_title) == (2, 3, "Chapter One")
    assert alice.transcript == "“Please bring the keys before the old bell rings.”"
    result = extract_series_sample(str(path), alice, tmp_path, upload_root=tmp_path)
    samples, rate = soundfile.read(result)
    assert rate == RATE
    assert len(samples) == round(alice.duration * rate)
    frequencies = np.fft.rfftfreq(len(samples), 1 / rate)
    assert frequencies[np.argmax(abs(np.fft.rfft(samples)))] == pytest.approx(520, abs=0.5)
    assert soundfile.info(result).subtype == "PCM_16"

    with path.open("ab") as changed:
        changed.write(b"source changed")
    with pytest.raises(WebSeriesSampleError, match="changed"):
        extract_series_sample(str(path), alice, tmp_path, upload_root=tmp_path)


def test_skips_mixed_and_unquoted_attributions_but_preserves_multiline_speech(tmp_path):
    texts = [
        "The rain runs down the outside of the window.\n\n",
        "“Wait—“ She presses her ear against the door. ",
        "Nobody in the corridor stirs. “Keep your voice down. ",
        "They’ll hear every word we say.”\n\n",
        "She takes a step back and reaches for the handle.\n\n",
        "“The door is open.” She keeps both hands clear.\n\n",
        "“Please bring the keys before dark. ",
        "I’ll wait for you beside the gate.\n\n",
        "“Come alone if you can.”\n\n",
        "The light in the corridor flickers and then goes out.\n\n",
    ]
    groups = [_group(text, dialog=0 < i < 9) for i, text in enumerate(texts)]
    session = _session(groups, tuple(UtteranceAttribution(lines, "ALICE") for lines in (
        (1, 2, 3), (4,), (5,), (6, 7), (8,),
    )))
    path = _write_abr(tmp_path / "reading.flac", [
        TimedPhrase(text, i * 4.2, (i + 1) * 4.2) for i, text in enumerate(texts)
    ], len(texts) * 4.2)

    result = find_series_samples(session, str(path), upload_root=tmp_path)

    alice, = result["ALICE"]
    assert (alice.first_line, alice.last_line) == (7, 9)
    assert alice.transcript == " ".join(text.strip() for text in texts[6:9])
    assert "ADA" not in result


def test_review_prefers_confirmed_speaker_and_withholds_mixed_and_uncertain_clips():
    session = _session([_group("The rain runs down the outside of the window.")])
    uncertain, mixed, unreviewed, confirmed = (
        SeriesSample("ALICE", start, start + 3, text, 1, 1, "Chapter One", delivery_rank=-start)
        for start, text in ((0, "Uncertain"), (4, "Mixed"), (8, "Unreviewed"), (12, "Confirmed"))
    )
    narrator = SeriesSample("ADA", 16, 20, "Narration", 1, 1, "Chapter One")
    shortlist = {"ALICE": (uncertain, mixed, unreviewed, confirmed), "ADA": (narrator,)}
    candidates = {candidate.text: candidate for candidate in series_sample_review_candidates(session, shortlist)}
    assert candidates["Narration"].is_narrator
    assert not candidates["Confirmed"].is_narrator

    result = rank_series_sample_reviews(shortlist, {
        candidates["Mixed"].candidate_id: SeriesDeliveryJudgment("ordinary", "Level delivery.", "mixed", "Several voices."),
        candidates["Uncertain"].candidate_id: SeriesDeliveryJudgment("ordinary", "Level delivery.", "uncertain", "Unclear speaker."),
        candidates["Confirmed"].candidate_id: SeriesDeliveryJudgment(
            "highly_performed", "Projected speech.", "single_speaker", "Only Alice speaks."
        ),
    })

    assert result == {}


def test_skips_overlaps_zero_timing_and_book_break_effects(tmp_path):
    groups = [_group(text) for text in (
        "Sunlight shone down across the field.", "The hills hid the old bridge.",
        "Squirrels rest near the tall hollow tree.", "'This is a written title on the wall.'",
        "The distant mountains vanished into the fog.", "A silver chandelier hung above the table.",
    )]
    groups[3].is_dialog = True
    groups[4].phrases[0].reason = Reason.SPACE_BREAK
    session = _session(groups, (UtteranceAttribution((3,), "NOT_SPEECH"),))
    times = [(0, 3.5), (3.4, 7), (0, 0), (7, 10.5), (10.5, 14), (14, 17.5)]
    path = _write_abr(tmp_path / "reading.flac", [
        TimedPhrase(group.text, start, end) for group, (start, end) in zip(groups, times, strict=True)
    ], 17.5, break_audio=True)
    result = find_series_samples(session, str(path), upload_root=tmp_path, for_review=True)
    assert [sample.transcript for sample in result["ADA"]] == [groups[-1].text]


def test_rejects_wrong_book_silent_audio_and_out_of_root_upload(tmp_path):
    session = _session([_group("The hillside was covered in frost before the sun rose.")])
    outside = tmp_path / "other"
    outside.mkdir()
    path = _write_abr(tmp_path / "fiction.flac", [TimedPhrase(session.book.phrase_groups[0].text, 0, 4)], 4, silent=True)
    assert find_series_samples(session, str(path), upload_root=tmp_path) == {}
    with pytest.raises(WebSeriesSampleError, match="Upload"):
        find_series_samples(session, str(path), upload_root=outside)
    wrong = _session([_group("Engineers carefully insulated each critical instrument from external vibration.")])
    with pytest.raises(WebSeriesSampleError, match="does not match"):
        find_series_samples(wrong, str(path), upload_root=tmp_path)


def test_skips_mismatched_text_while_enforcing_model_length(tmp_path):
    text = [
        "The lighthouse keeper watched white birds circle the pier.",
        "Tall waves rolled beneath the abandoned eastern docks.",
        "Salty spray blew through the trees beyond the harbor.",
        "Nobody crossed the bridge before the afternoon rain.",
        "New footprints filled with rain beside an unlocked gate.",
        "The sun went down slowly behind the small island.",
    ]
    session = _session([_group(line) for line in text])
    source = list(text)
    source[2] = source[2].replace("trees", "shrubs")
    path = _write_abr(tmp_path / "reading.flac", [
        TimedPhrase(line, index * 2.6, (index + 1) * 2.6) for index, line in enumerate(source)
    ], 15.6)
    with pytest.raises(WebSeriesSampleError, match="at most 5 seconds"):
        find_series_samples(session, str(path), upload_root=tmp_path, model_id="auk_sglomni")
    result = find_series_samples(session, str(path), upload_root=tmp_path, for_review=True)
    assert all("Salty spray" not in sample.transcript for sample in result["ADA"])


def test_breeze_prefers_a_long_single_speaker_reference_and_omits_subminimum_speech(tmp_path):
    groups = [_group(text) for text in (
        "The lighthouse keeper watched white birds circle the pier.",
        "Tall waves rolled beneath the abandoned eastern docks.",
        "Salty spray blew through the trees beyond the harbor.",
        "Nobody crossed the bridge before the afternoon rain.",
        "New footprints filled with rain beside an unlocked gate.",
    )]
    groups.append(_group("“I'll wait for you beside the gate.”", dialog=True))
    session = _session(groups, (UtteranceAttribution((5,), "ALICE"),))
    path = _write_abr(tmp_path / "reading.flac", [
        TimedPhrase(group.text, index * 4.3, (index + 1) * 4.3) for index, group in enumerate(groups)
    ], 25.8)
    result = find_series_samples(session, str(path), upload_root=tmp_path, model_id="venv-breeze")
    first = result["ADA"][0]
    assert 15 <= first.duration <= 20
    assert first.last_line <= 5
    assert "ALICE" not in result
    output = extract_series_sample(str(path), first, tmp_path, upload_root=tmp_path)
    assert soundfile.info(output).duration == pytest.approx(first.duration)


def test_prefers_ordinary_short_reference_and_holds_performed_only_voice(tmp_path):
    groups = [
        _group("“Get back from the window! I told you to leave this room and wait outside by the old gate until the watch is done!”", dialog=True),
        _group("After the danger passed, they sat around the kitchen table."),
        _group("“I left the keys in the small bowl on the table, if you need them later.”", dialog=True),
        _group("“They will open the doors after lunch.”", dialog=True),
        _group("“Nobody must know that I was here!”", dialog=True),
    ]
    session = _session(groups, (
        UtteranceAttribution((0,), "ALICE", delivery=DeliveryCue(direction="shouting")),
        UtteranceAttribution((2,), "ALICE"),
        UtteranceAttribution((3,), "MARA"),
        UtteranceAttribution((4,), "NIA", delivery=DeliveryCue(direction="whispering")),
    ))
    session = replace(session, roster=Roster((*session.roster.characters, RosterCharacter("MARA", "Mara"),
                                             RosterCharacter("NIA", "Nia"))))
    times = [(0, 17), (17, 22), (22, 32), (32, 37), (37, 42)]
    path = tmp_path / "voices.flac"
    time = np.arange(42 * RATE) / RATE
    signal = np.where(time < 17, 0.62, 0.16) * np.sin(2 * np.pi * 180 * time)
    soundfile.write(path, signal, RATE)
    metadata = AppMetadata([TimedPhrase(group.text, start, end) for group, (start, end) in zip(groups, times, strict=True)],
                           "Book 1", ABR_VERSION, [], "", False, {}, [])
    assert AppMetadata.save_to_flac(metadata, str(path)) == ""

    ranked = find_series_samples(session, str(path), upload_root=tmp_path, model_id="venv-breeze")

    assert [sample.duration for sample in ranked["ALICE"]] == [10, 17]
    assert ranked["ALICE"][0].auto_save
    assert not ranked["ALICE"][1].auto_save
    assert "MARA" not in ranked and "NIA" not in ranked
    assert ranked == find_series_samples(session, str(path), upload_root=tmp_path, model_id="venv-breeze")


def test_packs_three_distinct_reviewed_references_without_reusing_or_padding_short_speech(tmp_path):
    path = tmp_path / "edits.flac"
    _write_abr(path, [], 52)
    identity = web_series_samples._source_identity(str(path), tmp_path)
    clips = [SeriesSample("ALICE", i * 8, i * 8 + length, f"Passage {i}.", i + 1, i + 1, "One", identity)
             for i, length in enumerate((6, 6, 6, 4, 4, 4, 3))]
    reviews = {web_series_samples._review_id(clip): SeriesDeliveryJudgment(
        "ordinary", "Conversational.", "single_speaker", "All Alice."
    ) for clip in clips[:-1]}
    result = rank_series_sample_reviews({"ALICE": clips}, reviews)["ALICE"]
    assert len(result) == 3
    parts = [part for take in result for part in take.source_parts]
    assert len(parts) == len(set(p.start for p in parts)) == 6
    assert clips[-1].start not in [part.start for part in parts]
    files = extract_series_samples(str(path), result, tmp_path, upload_root=tmp_path)
    for take, wav in zip(result, files, strict=True):
        assert take.transcript == " ".join(p.transcript for p in take.source_parts)
        assert sum(p.duration for p in take.parts) >= 10
        assert soundfile.info(wav).duration == pytest.approx(take.duration)
    assert rank_series_sample_reviews({"ALICE": clips[3:5]}, reviews) == {}
    with pytest.raises(WebSeriesSampleError, match="invalid timings"):
        extract_series_sample(str(path), clips[0], tmp_path, upload_root=tmp_path)


def test_model_cap_at_floor_accepts_exact_single_without_padding_or_overrunning_joins():
    clips = [SeriesSample("ALICE", start, start + seconds, str(start), 1, 1, "A")
             for start, seconds in ((0, 5), (7, 5), (20, 10))]
    results = web_series_samples._select_references(clips, minimum=10, maximum=10)
    assert results == (clips[2],)


def test_short_passages_fill_three_references_only_when_enough_distinct_material_exists():
    clips = [SeriesSample("ALICE", index * 3, index * 3 + 1.8, str(index), 1, 1, "A") for index in range(18)]
    assert len(web_series_samples._select_references(clips[:-1], minimum=10, maximum=20)) == 2
    assert len(web_series_samples._select_references(clips, minimum=10, maximum=20)) == 3
