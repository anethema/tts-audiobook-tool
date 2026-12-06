from pathlib import Path
from threading import Event

import av
import numpy as np
import pytest

from tts_audiobook_tool.sound.audio_writers import (
    AacWriter, AudioWriteError, Chapter, ParallelAacWriter, open_writer, staging_path_for,
)
from tts_audiobook_tool.sound.parallel_aac import AacGroupProcesses


pytestmark = pytest.mark.no_ffmpeg_exe
RATE = 48000


@pytest.fixture(autouse=True)
def short_groups(monkeypatch):
    monkeypatch.setattr(ParallelAacWriter, "TARGET_SECONDS", 1)
    monkeypatch.setattr(ParallelAacWriter, "BUFFER_SECONDS", 2)


def _tone(length):
    t = np.arange(length) / RATE
    return (0.20 * np.sin(2 * np.pi * 487 * t) + 0.12 * np.sin(2 * np.pi * 700 * t)).astype("float32")


def _read(path):
    with av.open(str(path)) as container:
        duration = container.streams.audio[0].duration
        chapters = container.chapters()
        tags = container.metadata
        pcm = np.concatenate([frame.to_ndarray() for frame in container.decode(audio=0)], axis=1)
    with av.open(str(path)) as container:
        packets = [(p.pts, p.duration, bytes(p)) for p in container.demux(audio=0) if p.size]
    return duration, chapters, tags, pcm, packets


@pytest.mark.parametrize("workers", [4, 6])
def test_real_silent_joins_keep_the_original_sample_grid_and_chapters(tmp_path, monkeypatch, workers):
    pause = np.zeros(14533, dtype="float32")
    piece = np.concatenate([_tone(54063), pause])
    pcm = np.concatenate([piece, piece, _tone(191101), pause, piece, _tone(1777)])
    # The middle passage crosses the bound on buffered PCM. A later pause
    # must permit parallel encoding to resume without resetting its timing.
    cuts = []
    original = ParallelAacWriter._consume

    def record(self, count, *, finish):
        if finish:
            cuts.append(self._start + count)
        return original(self, count, finish=finish)

    monkeypatch.setattr(ParallelAacWriter, "_consume", record)
    chapters = [
        Chapter(0, len(piece) / RATE, "One"),
        Chapter(len(piece) / RATE, len(pcm) / RATE, "Two"),
    ]
    files = [tmp_path / "reference.m4b", tmp_path / "parallel.m4b"]
    for count, path in zip([1, workers], files):
        with open_writer(str(path), RATE, 1, metadata={"title": "Example"}, aac_workers=count) as writer:
            for offset in range(0, len(pcm), 797):
                writer.write(pcm[offset:offset + 797])
            writer.set_chapters(chapters)

    baseline, result = (_read(path) for path in files)
    assert result[:3] == baseline[:3]
    assert result[0] == len(pcm)
    assert result[1][1]["start"] == len(piece)
    assert result[3].shape == baseline[3].shape
    assert [(p, d) for p, d, _ in result[4]] == [(p, d) for p, d, _ in baseline[4]]
    assert len(cuts) >= 4 and cuts[-1] == len(pcm)
    for cut in cuts[:-1]:
        assert cut % 1024 == 0
        assert not np.any(pcm[cut - 3072:cut + 3072])
        assert np.max(np.abs(result[3][:, cut - 1024:cut + 1024])) < 1e-8
    assert np.corrcoef(result[3][0, :len(pcm)], pcm)[0, 1] > 0.995


def test_unsplittable_stereo_stream_is_bounded_and_matches_continuous_encoder(tmp_path):
    data = np.stack([np.zeros(7 * RATE + 39, dtype="float32"), _tone(7 * RATE + 39)], axis=1)
    reference, parallel = tmp_path / "baseline.m4b", tmp_path / "parallel.m4b"
    with AacWriter(str(reference), RATE, 2) as serial:
        serial.write(data)
    with open_writer(str(parallel), RATE, 2, aac_workers=6) as writer:
        writer.write(data)
        assert writer._serial is not None and not writer._pending
        assert not writer._processes._children
        assert writer._size <= 2 * RATE
    assert _read(parallel)[4] == _read(reference)[4]


def test_missing_pyav_packet_data_api_keeps_threaded_encoding(tmp_path, monkeypatch):
    monkeypatch.delattr(av.packet, "packet_sidedata_type_from_literal")
    path = tmp_path / "book.m4b"
    with open_writer(str(path), RATE, 1, aac_workers=6) as writer:
        assert writer._processes is None
        writer.write(np.zeros(RATE // 2, dtype="float32"))
    assert _read(path)[0] == RATE // 2


@pytest.mark.parametrize("stop", ["cancel", "failure", "empty"])
def test_abort_releases_workers_and_preserves_previous_output(tmp_path, monkeypatch, stop):
    path = tmp_path / "book.m4b"
    path.write_bytes(b"existing")
    entered = Event()

    def worker(self, data, start):
        entered.set()
        if stop == "cancel":
            assert self._stopping.wait(10)
        raise RuntimeError("worker failed")

    monkeypatch.setattr(ParallelAacWriter, "_encode_group", worker)
    writer = open_writer(str(path), RATE, 1, aac_workers=2,
                         cancel_check=lambda: stop == "cancel" and entered.is_set())
    with pytest.raises(AudioWriteError, match={"cancel": "Interrupted", "failure": "worker failed",
                                             "empty": "no audio"}[stop]):
        with writer:
            if stop != "empty":
                writer.write(np.zeros(RATE // 2, dtype="float32"))
    assert not writer.is_open
    assert not any(t.is_alive() for t in writer._pool._threads)
    assert path.read_bytes() == b"existing"
    assert not Path(staging_path_for(str(path))).exists()


@pytest.mark.parametrize("stop", ["cancel", "exit"])
def test_failed_process_export_reaps_child_and_preserves_previous_output(tmp_path, monkeypatch, stop):
    path = tmp_path / "book.m4b"
    path.write_bytes(b"existing")
    launched = Event()
    children = []
    original = AacGroupProcesses._child

    def capture_child(self):
        child = original(self)
        children.append(child)
        if stop == "exit":
            child.kill()
        launched.set()
        return child

    monkeypatch.setattr(AacGroupProcesses, "_child", capture_child)
    writer = open_writer(str(path), RATE, 1, aac_workers=6,
                         cancel_check=lambda: stop == "cancel" and launched.is_set())
    expected = "Interrupted" if stop == "cancel" else "worker exited"
    with pytest.raises(AudioWriteError, match=expected), writer:
        writer.write(np.zeros(RATE // 2, dtype="float32"))
    assert len(children) == 1
    child, = children
    assert child.returncode is not None and child.stdin.closed and child.stdout.closed
    assert path.read_bytes() == b"existing"
    assert not Path(staging_path_for(str(path))).exists()
