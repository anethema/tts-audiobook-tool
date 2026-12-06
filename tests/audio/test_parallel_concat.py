from pathlib import Path
from threading import Barrier, Event, get_ident
from types import SimpleNamespace

import av
import numpy as np
import pytest
import soundfile

from tts_audiobook_tool import concat_util
from tts_audiobook_tool.app_types import HighShelfEq, NormalizationType, RoomReverb, RoomReverbStereo, Sound
from tts_audiobook_tool.app_types.phrase import Phrase, Reason
from tts_audiobook_tool.concat_util import ConcatRenderResult, ConcatUtil
from tts_audiobook_tool.reason_pauses import ReasonPauseTypes
from tts_audiobook_tool.sound import assembly_preparation, audio_writers
from tts_audiobook_tool.sound.aac_packet_export import AacPacketExport
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil
from tts_audiobook_tool.sound.sound_pipeline import SoundPipeline


@pytest.mark.no_ffmpeg_exe
@pytest.mark.parametrize("suffix", [".flac", ".m4a"])
def test_native_parallel_preparation_preserves_timing_and_stereo_mix(tmp_path, monkeypatch, suffix):
    sample_rate = 24_000
    time = np.arange(sample_rate // 2) / sample_rate
    clips = []
    for index in range(3):
        clip = tmp_path / f"segment {index}{suffix}"
        voice = (0.4 * np.sin(2 * np.pi * (150 + 90 * index) * time)).astype(np.float32)
        data = np.concatenate([
            np.zeros(sample_rate // 5, np.float32), voice, np.zeros(sample_rate // 2, np.float32),
            voice, np.zeros(sample_rate // 6, np.float32),
        ])
        if suffix == ".m4a":
            assert SoundFileUtil.save_aac(Sound(data, sample_rate), str(clip), "96k") == ""
        else:
            soundfile.write(clip, data, sample_rate, format="FLAC")
        clips.append((Phrase(f"Segment {index}.", Reason.SENTENCE), str(clip)))
    clips.insert(1, (Phrase("Unavailable audio.", Reason.SENTENCE), ""))

    options = dict(
        phrases_and_paths=clips, use_break_sound_effect=True, high_shelf=HighShelfEq.MODERATE,
        reason_pauses=ReasonPauseTypes.NORMAL.value, print_progress=False, limit_silence_gaps=True,
        limit_silence_gaps_duration=0.26, room_tone_db=-75,
        room_reverb_stereo=RoomReverbStereo.LATE_W100,
        voice_pans=[-0.8, 0.0, 0.4, 0.8],
        voice_reverbs=[RoomReverb.SMALL_DRR17, RoomReverb.OFF, RoomReverb.MEDIUM_DRR21, RoomReverb.OFF],
        loudness=NormalizationType.DEFAULT.value,
    )
    serial_path = tmp_path / "serial.flac"
    serial = ConcatUtil.concatenate_sound_segments(str(serial_path), **options, _preparation_workers=1)
    assert isinstance(serial, ConcatRenderResult)
    assert serial.durations[1] == 0.0
    assert serial.gap_trim_count == 3

    render = SoundPipeline.make_concat_rendered_sound_segment
    overlap = Barrier(2, timeout=10)

    def concurrent_render(phrase: Phrase, path: str, *args, **kwargs):
        if Path(path).stem in ("segment 0", "segment 1"):
            overlap.wait()
        return render(phrase, path, *args, **kwargs)

    monkeypatch.setattr(concat_util, "assembly_cpu_count", lambda: 3)
    monkeypatch.setattr(assembly_preparation, "_preparation_budget", lambda _: 64 * 1024**2)
    monkeypatch.setattr(SoundPipeline, "make_concat_rendered_sound_segment", staticmethod(concurrent_render))
    parallel_path = tmp_path / "parallel.flac"
    parallel = ConcatUtil.concatenate_sound_segments(str(parallel_path), **options)
    assert isinstance(parallel, ConcatRenderResult)
    assert parallel.durations == serial.durations
    for actual, expected in zip(parallel.gap_trim_maps, serial.gap_trim_maps):
        if expected is None:
            assert actual is None
        else:
            assert actual is not None
            assert actual.trims == expected.trims
    serial_data, serial_rate = soundfile.read(serial_path, dtype="int16")
    parallel_data, parallel_rate = soundfile.read(parallel_path, dtype="int16")
    assert serial_rate == parallel_rate == 48_000
    np.testing.assert_array_equal(parallel_data, serial_data)


def test_preparation_drains_before_running_an_oversize_clip(monkeypatch):
    monkeypatch.setattr(assembly_preparation, "_preparation_budget", lambda _: 6)
    owner_thread = get_ident()
    second_finished = Event()
    finished = []

    def prepare(index, _cancelled):
        if index == 0:
            assert second_finished.wait(timeout=10)
        finished.append(index)
        if index == 1:
            second_finished.set()
        if index == 2:
            assert finished == [1, 0, 2]
            assert get_ident() == owner_thread
        else:
            assert get_ident() != owner_thread
        return index

    estimates = [3, 3, 7, 2]
    prepared = assembly_preparation.prepare_in_order(
        range(len(estimates)), prepare, estimates.__getitem__, lambda: False, workers=2,
    )
    assert list(prepared) == [(0, 0), (1, 1), (2, 2), (3, 3)]


@pytest.mark.no_ffmpeg_exe
@pytest.mark.parametrize(
    "available_cpus, available_gib, clip_count, expected_preparation, expected_aac",
    [(4, 8, 2, 1, 2), (32, 8, 20, 19, 12), (32, 2, 2, 2, 4)],
)
def test_native_m4b_shares_available_cpus_with_aac(
    tmp_path, monkeypatch, available_cpus, available_gib, clip_count, expected_preparation, expected_aac,
):
    sample_rate = 48_000
    time = np.arange(sample_rate) / sample_rate
    source = tmp_path / "segment.flac"
    soundfile.write(source, 0.4 * np.sin(2 * np.pi * 150 * time), sample_rate, format="FLAC")
    phrases_and_paths = [
        (Phrase("First.", Reason.SECTION_BREAK), str(source)),
        *[(Phrase("Following.", Reason.SENTENCE), str(source)) for _ in range(clip_count - 1)],
    ]
    prep_worker_counts = []
    writer_options = []
    original_prepare = assembly_preparation.prepare_in_order
    original_open_writer = audio_writers.open_writer

    def prepare_in_order(indices, prepare, estimate_bytes, interrupted, workers):
        prep_worker_counts.append(workers)
        return original_prepare(indices, prepare, estimate_bytes, interrupted, workers)

    def open_writer(*args, **kwargs):
        writer_options.append(kwargs)
        return original_open_writer(*args, **kwargs)

    monkeypatch.setattr(concat_util, "assembly_cpu_count", lambda: available_cpus)
    monkeypatch.setattr(concat_util.psutil, "virtual_memory", lambda: SimpleNamespace(available=available_gib * 1024**3))
    monkeypatch.setattr(concat_util, "_MIN_PARALLEL_AAC_CLIPS", 2)
    monkeypatch.setattr(concat_util, "_MIN_PARALLEL_AAC_SECONDS", 1.5)
    if available_cpus == 32:
        # Model book-length input without encoding minutes of fixture audio.
        monkeypatch.setattr(
            concat_util, "inspect_clip_preparation",
            lambda *_args: assembly_preparation.ClipPreparation(duration=400.0, bytes_needed=8 * 1024**2),
        )
    monkeypatch.setattr(concat_util, "prepare_in_order", prepare_in_order)
    monkeypatch.setattr(audio_writers, "open_writer", open_writer)
    destination = tmp_path / "export.m4b"

    result = ConcatUtil.concatenate_sound_segments(
        str(destination), phrases_and_paths, use_break_sound_effect=False,
        high_shelf=HighShelfEq.DISABLED, reason_pauses=ReasonPauseTypes.NORMAL.value,
        print_progress=False,
        make_chapters=lambda durations: [
            audio_writers.Chapter(0.0, durations[0], "First."),
            audio_writers.Chapter(durations[0], sum(durations), "Second."),
        ],
    )

    assert isinstance(result, ConcatRenderResult)
    assert prep_worker_counts == [expected_preparation]
    assert [kwargs.get("aac_workers") for kwargs in writer_options] == [expected_aac]
    with av.open(str(destination)) as container:
        chapters = container.chapters()
        assert [chapter["metadata"]["title"] for chapter in chapters] == ["First.", "Second."]
        assert float(chapters[1]["start"] * chapters[1]["time_base"]) == pytest.approx(
            result.durations[0], abs=1 / sample_rate,
        )


@pytest.mark.no_ffmpeg_exe
def test_packet_export_reads_takes_once_and_preserves_serial_audio(tmp_path, monkeypatch):
    sample_rate = 48_000
    time = np.arange(sample_rate) / sample_rate
    pairs = []
    for index in range(4):
        source = tmp_path / f"take {index}.m4a"
        data = (0.2 * np.sin(2 * np.pi * (190 + 50 * index) * time)).astype(np.float32)
        clip = Sound(data, sample_rate)
        bitrate = "64k" if index == 1 else "96k"
        assert SoundFileUtil.save_aac(clip, str(source), bitrate) == ""
        pairs.append((Phrase(f"Line {index}.", Reason.SENTENCE), str(source)))

    options = dict(
        phrases_and_paths=pairs, use_break_sound_effect=False, high_shelf=HighShelfEq.DISABLED,
        reason_pauses=ReasonPauseTypes.NORMAL.value, print_progress=False,
        aac_bitrate="96k", loudness=NormalizationType.DEFAULT.value,
    )
    serial_path = tmp_path / "serial.m4b"
    serial = ConcatUtil.concatenate_sound_segments(str(serial_path), **options, _preparation_workers=1)
    assert isinstance(serial, ConcatRenderResult)

    original_read = AacPacketExport.read_take
    original_render = SoundPipeline.make_concat_rendered_sound_segment
    owner = get_ident()
    reads = []
    decoded = []

    def read_take(self, path, loudness, volume_db):
        assert get_ident() == owner
        reads.append(path)
        return original_read(self, path, loudness, volume_db)

    def render(phrase, path, *args, **kwargs):
        decoded.append(path)
        return original_render(phrase, path, *args, **kwargs)

    def unexpected_header_inspection(*_args):
        pytest.fail("Packet export re-read a clip's header for preparation")

    monkeypatch.setattr(concat_util, "_MIN_PARALLEL_AAC_CLIPS", 4)
    monkeypatch.setattr(concat_util, "assembly_cpu_count", lambda: 6)
    monkeypatch.setattr(concat_util, "inspect_clip_preparation", unexpected_header_inspection)
    monkeypatch.setattr(AacPacketExport, "read_take", read_take)
    monkeypatch.setattr(SoundPipeline, "make_concat_rendered_sound_segment", staticmethod(render))
    parallel_path = tmp_path / "parallel.m4b"
    parallel = ConcatUtil.concatenate_sound_segments(str(parallel_path), **options)

    assert reads == [path for _, path in pairs]
    assert decoded == [pairs[1][1]]
    assert parallel == serial
    assert parallel_path.read_bytes() == serial_path.read_bytes()
