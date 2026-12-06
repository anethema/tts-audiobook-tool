import json
from dataclasses import replace
from pathlib import Path
from threading import Event

import av
import numpy as np
import pytest

from tts_audiobook_tool.app_support.interrupts import Interrupts
from tts_audiobook_tool.app_types import HighShelfEq, NormalizationType, Sound
from tts_audiobook_tool.app_types.phrase import Phrase, Reason
from tts_audiobook_tool.concat_util import ConcatRenderResult, ConcatUtil
from tts_audiobook_tool.constants import APP_SAMPLE_RATE
from tts_audiobook_tool.reason_pauses import ReasonPauseTypes
from tts_audiobook_tool.sound.aac_checkpoint import (
    AacTakeProfile, CHECKPOINT_NORMALIZATION, DEFAULT_LEVEL_TAG, FRAME_SAMPLES, PROFILE_TAG, read_take,
)
from tts_audiobook_tool.sound.aac_packet_export import (
    AacPacketExport, PacketExportUnavailable, is_packet_copy_candidate,
)
from tts_audiobook_tool.sound.audio_writers import AacWriter, AudioWriteError, Chapter, staging_path_for
from tts_audiobook_tool.sound.loudness_leveling import LoudnessLeveling
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil


pytestmark = pytest.mark.no_ffmpeg_exe
SR = APP_SAMPLE_RATE
PAUSES = ReasonPauseTypes.NORMAL.value


def _take(directory: Path, index: int, samples: int = 9001) -> tuple[str, np.ndarray]:
    path = str(directory / f"take-{index} ü.m4a")
    x = np.asarray(0.18 * np.cos((index + 15) * np.arange(samples) / 127), dtype=np.float32)
    assert SoundFileUtil.save_aac(Sound(x, SR), path) == ""
    return path, x


def _packet_payloads(path: str, audio_index: int = 0) -> dict[int, bytes]:
    with av.open(path) as file:
        return {packet.pts: bytes(packet) for packet in file.demux(audio=audio_index) if packet.size}


def _export(path: Path, pairs, **kwargs):
    result = ConcatUtil.concatenate_sound_segments(
        str(path), pairs, False, HighShelfEq.DISABLED, kwargs.pop("reason_pauses", PAUSES),
        kwargs.pop("print_progress", False),
        loudness=NormalizationType.DEFAULT.value, **kwargs,
    )
    assert isinstance(result, ConcatRenderResult), result
    return result


def test_saved_take_has_original_level_and_exact_sample_count(tmp_path: Path):
    path, input_audio = _take(tmp_path, 0, 1025)
    with av.open(path) as file:
        profile = AacTakeProfile.from_tags(file.metadata)
        assert len(file.streams.audio) == 1
        assert DEFAULT_LEVEL_TAG not in file.metadata
        assert profile.samples == len(input_audio) == file.streams.audio[0].duration
        assert profile.gain_db == -3.0
    original = SoundFileUtil.load(path)
    leveled, rate = read_take(path, original_level=False)
    assert original.sr == rate == SR
    assert len(original.data) == len(leveled) == len(input_audio)
    np.testing.assert_allclose(original.data * 10 ** (-3 / 20), leveled, atol=1e-6)


def _peak_limited_sound() -> Sound:
    time = np.arange(SR * 2 + 317) / SR
    tone = np.sin(2 * np.pi * 550 * time).astype(np.float32)
    audio = 0.025 * tone
    for peak in (26400, 60000):
        audio[peak:peak + 512] = 0.85 * tone[peak:peak + 512] * np.sin(np.linspace(0, np.pi, 512)) ** 2
    return Sound(audio, SR)


def test_peak_limited_checkpoint_preserves_original_and_copies_default_track(tmp_path: Path, capsys):
    path = str(tmp_path / "peak ü.m4a")
    sound = _peak_limited_sound()
    expected_level = LoudnessLeveling.level(sound, CHECKPOINT_NORMALIZATION)
    assert expected_level.limiter_reduction_db > 6.0
    assert SoundFileUtil.save_aac(sound, path, bitrate="128k") == ""
    with av.open(path) as file:
        primary, alternate = file.streams.audio
        assert file.streams.best("audio").index == primary.index
        assert primary.disposition & av.stream.Disposition.default
        assert not alternate.disposition & av.stream.Disposition.default
        assert primary.duration == alternate.duration == len(sound.data)
        assert primary.codec_context.extradata == alternate.codec_context.extradata
        assert primary.start_time == alternate.start_time == 0
        tags = file.metadata
    profile = AacTakeProfile.from_tags(tags)
    assert profile.gain_db is None and profile.bitrate == 128000
    alternate_profile, reduction = profile.default_level_track(tags)
    assert profile.leading_silence > alternate_profile.leading_silence
    assert reduction == expected_level.limiter_reduction_db
    prior_tags = tags.copy()
    prior_alternate = json.loads(tags[DEFAULT_LEVEL_TAG])
    del prior_alternate["limiter_reduction_db"]
    prior_tags[DEFAULT_LEVEL_TAG] = json.dumps(prior_alternate)
    assert profile.default_level_track(prior_tags) == (alternate_profile, 0.0)

    original = str(tmp_path / "legacy.m4a")
    with AacWriter(original, SR, 1, "128k", {PROFILE_TAG: tags[PROFILE_TAG]}, checkpoint=True) as writer:
        writer.write(sound.data)
    assert _packet_payloads(path) == _packet_payloads(original)
    np.testing.assert_array_equal(read_take(path)[0], read_take(original)[0])
    assert len(read_take(path)[0]) == len(sound.data)
    assert is_packet_copy_candidate(path, "128k", CHECKPOINT_NORMALIZATION, 0.0)
    assert not is_packet_copy_candidate(original, "128k", CHECKPOINT_NORMALIZATION, 0.0)
    assert not is_packet_copy_candidate(path, "96k", CHECKPOINT_NORMALIZATION, 0.0)
    assert not is_packet_copy_candidate(path, "128k", CHECKPOINT_NORMALIZATION, -3.0)

    output = tmp_path / "leveled.m4b"
    pairs = [(Phrase("Peak.", Reason.PHRASE), path)] * 2
    result = _export(output, pairs, aac_bitrate="128k", print_progress=True)
    assert f"peak-limited 2 (max {reduction:.1f} dB)" in capsys.readouterr().out
    output_packets = _packet_payloads(str(output))
    leveled_packets = _packet_payloads(path, 1)
    for start in (0, round(result.durations[0] * SR)):
        assert all(output_packets[start + pts] == payload for pts, payload in leveled_packets.items())
    with av.open(str(output)) as file:
        track, = file.streams.audio
        assert track.duration == round(sum(result.durations) * SR)
        decoded = np.concatenate([frame.to_ndarray()[0] for frame in file.decode(audio=0)])
    np.testing.assert_allclose(decoded[:len(sound.data)], expected_level.sound.data, atol=0.025)

    raw_book = tmp_path / "raw.m4b"
    reader = AacPacketExport(str(raw_book), path, "128k", None)
    try:
        take = reader.read_take(path, None, 0.0)
        assert take is not None and tuple(_packet_payloads(path).values()) == take.packets
    finally:
        reader.abort()


def test_stale_default_level_track_falls_back_to_original(tmp_path: Path):
    sound = _peak_limited_sound()
    original = str(tmp_path / "checkpoint.m4a")
    assert SoundFileUtil.save_aac(sound, original) == ""
    with av.open(original) as file:
        metadata = {key: file.metadata[key] for key in (PROFILE_TAG, DEFAULT_LEVEL_TAG)}
    alternate = json.loads(metadata[DEFAULT_LEVEL_TAG])
    alternate["analysis_signature"] = "old normalization"
    metadata[DEFAULT_LEVEL_TAG] = json.dumps(alternate)
    stale = str(tmp_path / "stale.m4a")
    with AacWriter(stale, SR, 1, "96k", metadata, checkpoint=True, alternate_audio=sound.data) as writer:
        writer.write(sound.data)
    assert not is_packet_copy_candidate(stale, "96k", CHECKPOINT_NORMALIZATION, 0.0)
    assert is_packet_copy_candidate(stale, "96k", None, 0.0)
    np.testing.assert_array_equal(read_take(stale)[0], read_take(original)[0])


def test_invalid_alternate_track_keeps_existing_checkpoint(tmp_path: Path):
    path = tmp_path / "checkpoint.m4a"
    path.write_bytes(b"previous checkpoint")
    data = np.zeros(SR, dtype=np.float32)
    with pytest.raises(AudioWriteError, match="different sample count"):
        with AacWriter(str(path), SR, 1, alternate_audio=np.zeros(SR + 1, dtype=np.float32)) as writer:
            writer.write(data)
    assert path.read_bytes() == b"previous checkpoint"
    assert not Path(staging_path_for(str(path))).exists()


def test_packet_copy_preserves_takes_and_updates_actual_timing(tmp_path: Path):
    takes = [_take(tmp_path, i, 8300 + 123 * i)[0] for i in range(12)]
    pairs = [(Phrase(f"Line {i}.", Reason.PHRASE), path) for i, path in enumerate(takes)]
    output = tmp_path / "book.m4b"
    chapter_index = 5
    result = _export(
        output, pairs, container_metadata={"title": "Book"},
        make_chapters=lambda durations: [
            Chapter(0, sum(durations[:chapter_index]), "Start"),
            Chapter(sum(durations[:chapter_index]), sum(durations), "Next"),
        ],
    )
    output_packets = _packet_payloads(str(output))
    planned_samples = output_samples = 0
    for i, (path, duration) in enumerate(zip(takes, result.durations)):
        assert abs(output_samples - planned_samples) <= FRAME_SAMPLES // 2
        for pts, payload in _packet_payloads(path).items():
            assert output_packets[output_samples + pts] == payload
        planned_samples += 8300 + 123 * i + round(PAUSES.get_pause_for(Reason.PHRASE) * SR)
        output_samples += round(duration * SR)

    with av.open(str(output)) as file:
        assert file.streams.audio[0].duration == output_samples == planned_samples
        assert file.metadata["title"] == "Book"
        chapters = file.chapters()
        assert chapters[1]["metadata"]["title"] == "Next"
        assert float(chapters[1]["start"] * chapters[1]["time_base"]) == pytest.approx(
            sum(result.durations[:chapter_index]), abs=1 / SR,
        )
        decoded = np.concatenate([frame.to_ndarray()[0] for frame in file.decode(audio=0)])

    start = 0
    for path, duration in zip(takes, result.durations):
        expected, _ = read_take(path, original_level=False)
        # The guard and retained priming packet reproduce the isolated take's
        # onset and overlap, including the first transform after each join.
        np.testing.assert_allclose(decoded[start:start + len(expected)], expected, atol=0.01)
        start += round(duration * SR)
    assert not Path(staging_path_for(str(output))).exists()


@pytest.mark.parametrize("extension", ["flac", "m4b"])
def test_natural_pauses_apply_to_pcm_and_packet_exports(tmp_path: Path, extension: str):
    # The same saved takes go through PCM mixing for FLAC and packet copying for M4B.
    samples = 9001
    phrases = [
        Phrase("They stopped.", Reason.SENTENCE),
        Phrase("But she hesitated.", Reason.SENTENCE),
        Phrase("Then she spoke.", Reason.PARAGRAPH),
    ]
    pairs = [(phrase, _take(tmp_path, i, samples)[0]) for i, phrase in enumerate(phrases)]
    output = tmp_path / f"natural.{extension}"
    result = _export(output, pairs, reason_pauses=ReasonPauseTypes.NATURAL.value)
    targets = [samples + round(pause * SR) for pause in (0.55, 1.0, 0.9)]
    # Allow individual packet joins to round to AAC frames while the total stays exact.
    cumulative = np.cumsum(result.durations) * SR
    np.testing.assert_allclose(cumulative, np.cumsum(targets), atol=FRAME_SAMPLES // 2, rtol=0)
    assert round(cumulative[-1]) == sum(targets)


def test_short_pause_rebuilds_only_the_adjacent_takes(tmp_path: Path):
    samples = 9001
    paths = [_take(tmp_path, i, samples)[0] for i in range(4)]
    pairs = [
        (Phrase(f"Line {i}.", Reason.WORD if i == 1 else Reason.PHRASE), path)
        for i, path in enumerate(paths)
    ]
    pauses = replace(PAUSES, pauses={**PAUSES.pauses, Reason.WORD: 0.001})
    output = tmp_path / "short.m4b"
    before = _export(output, pairs, reason_pauses=pauses)
    packets = _packet_payloads(str(output))
    starts = [round(sum(before.durations[:i]) * SR) for i in range(len(pairs))]
    assert any(packets.get(starts[1] + pts) != payload for pts, payload in _packet_payloads(paths[1]).items())
    assert starts[2] == starts[1] + samples + 48
    for i in (0, 3):
        assert all(packets[starts[i] + pts] == payload for pts, payload in _packet_payloads(paths[i]).items())

    _take(tmp_path, 2, samples + 51)
    after = _export(output, pairs, reason_pauses=pauses)
    edited_packets = _packet_payloads(str(output))
    assert round((sum(after.durations) - sum(before.durations)) * SR) == 51
    for i in (0, 3):
        start = round(sum(after.durations[:i]) * SR)
        assert all(edited_packets[start + pts] == payload for pts, payload in _packet_payloads(paths[i]).items())


def test_cancelled_packet_export_preserves_prior_output(tmp_path: Path, monkeypatch):
    pairs = [(Phrase(f"Line {i}.", Reason.PHRASE), _take(tmp_path, i)[0]) for i in range(4)]
    output = tmp_path / "book.m4b"
    output.write_bytes(b"existing audiobook")
    read = AacPacketExport.read_take

    def read_then_cancel(self, path, loudness, volume_db):
        take = read(self, path, loudness, volume_db)
        if path == pairs[2][1]:
            Interrupts()._flag = True
        return take

    monkeypatch.setattr(AacPacketExport, "read_take", read_then_cancel)
    result = ConcatUtil.concatenate_sound_segments(
        str(output), pairs, False, HighShelfEq.DISABLED, PAUSES, False,
        loudness=NormalizationType.DEFAULT.value,
    )
    assert result == "Interrupted by user"
    assert output.read_bytes() == b"existing audiobook"
    assert not Path(staging_path_for(str(output))).exists()


def test_parallel_group_rebuild_preserves_packet_copy_timing_and_metadata(tmp_path: Path):
    template, audio = _take(tmp_path, 0)
    outputs = [tmp_path / "serial.m4b", tmp_path / "parallel.m4b"]
    adjustments = []
    for workers, path in zip((1, 4), outputs):
        writer = AacPacketExport(str(path), template, "96k", {"title": "Book"}, workers=workers)
        try:
            take = writer.read_take(template, NormalizationType.DEFAULT.value, 0.0)
            assert take is not None
            pause = FRAME_SAMPLES * 5
            writer.append(0, take, len(audio) + pause, final=False)
            assert writer._pool is None  # Pure copy does not start a worker pool.
            writer.append(1, take, len(audio) + 48, final=False)
            writer.append(2, audio, len(audio) + pause, final=False)
            writer.append(3, take, len(audio) + pause, final=False)
            writer.append(4, audio, len(audio) + pause, final=True)
            if workers > 1:
                assert writer._pool is not None and writer._queued
            adjustments.append(writer.sample_adjustments())
            duration = (len(audio) * 5 + pause * 4 + 48) / SR
            writer.close([Chapter(0, duration, "Chapter")])
        finally:
            writer.abort()
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    assert adjustments[0] == adjustments[1]
    with av.open(str(outputs[1])) as container:
        assert container.streams.audio[0].duration == round(duration * SR)
        assert container.metadata["title"] == "Book"
        assert container.chapters()[0]["metadata"]["title"] == "Chapter"


@pytest.mark.parametrize("cancel", [False, True])
def test_deferred_rebuild_error_and_cancellation_abort_output(tmp_path: Path, monkeypatch, cancel):
    template, audio = _take(tmp_path, 0)
    output = tmp_path / "book.m4b"
    output.write_bytes(b"existing audiobook")
    started = Event()

    def fail_worker(self, parts, content_end):
        started.set()
        if cancel:
            assert self._stopping.wait(3)
        raise PacketExportUnavailable("failed rebuild")

    monkeypatch.setattr(AacPacketExport, "_group_packets", fail_worker)
    writer = AacPacketExport(str(output), template, "96k", None, workers=4,
                             cancel_check=lambda: cancel and started.is_set())
    writer.append(0, audio, len(audio), final=True)
    error, message = (AudioWriteError, "Interrupted") if cancel else (PacketExportUnavailable, "failed rebuild")
    with pytest.raises(error, match=message):
        writer.close([])
    assert writer._pool is not None and not any(thread.is_alive() for thread in writer._pool._threads)
    assert output.read_bytes() == b"existing audiobook"
    assert not Path(staging_path_for(str(output))).exists()
