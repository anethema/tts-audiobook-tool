"""Assemble an AAC audiobook with a continuous, sample-counted media track."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from threading import Event
from typing import Sequence, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tts_audiobook_tool.app_types import NormalizationSpecs

from tts_audiobook_tool.constants import APP_SAMPLE_RATE
from tts_audiobook_tool.sound.aac_checkpoint import AacTakeProfile, CHECKPOINT_NORMALIZATION, FRAME_SAMPLES
from tts_audiobook_tool.sound.audio_writers import (
    AacWriter, AudioWriteError, Chapter, _DiscardableFile, _delete_silently,
    aac_bit_rate, set_mp4_chapters, staging_path_for,
)


TIME_BASE = Fraction(1, APP_SAMPLE_RATE)
# Limit the lookahead when no pause can host an independent AAC join.
MAX_PENDING_SAMPLES = 30 * APP_SAMPLE_RATE
MAX_QUEUED_SAMPLES = 4 * MAX_PENDING_SAMPLES
MAX_PACKET_REBUILD_WORKERS = 4


class PacketExportUnavailable(Exception):
    """This export requires one continuous waveform encode."""


def _audio_stream(stream):
    if (stream is not None and stream.time_base == TIME_BASE
            and stream.codec_context.name == "aac" and stream.codec_context.profile == "LC"
            and stream.codec_context.sample_rate == APP_SAMPLE_RATE
            and stream.codec_context.layout.name == "mono" and stream.codec_context.extradata):
        return stream
    return None


def _copy_source(container, bitrate: int, loudness: NormalizationSpecs | None, volume_db: float):
    stream = _audio_stream(container.streams.best("audio"))
    profile = AacTakeProfile.from_tags(container.metadata)
    if (stream is None or profile is None or stream.start_time != 0
            or stream.duration != profile.samples or profile.bitrate != bitrate):
        return None
    if profile.matches_normalization(loudness, volume_db):
        return stream, profile, 0.0
    if loudness != CHECKPOINT_NORMALIZATION or volume_db != 0:
        return None
    alternate_info = profile.default_level_track(container.metadata)
    audio = container.streams.audio
    if alternate_info is None or len(audio) != 2 or audio[0].index != stream.index:
        return None
    alternate = _audio_stream(audio[1])
    if (alternate is None or alternate.start_time != 0 or alternate.duration != profile.samples
            or alternate.codec_context.extradata != stream.codec_context.extradata):
        return None
    alternate_profile, limiter_reduction_db = alternate_info
    return alternate, alternate_profile, limiter_reduction_db


def is_packet_copy_candidate(
        path: str, bitrate: str, loudness: NormalizationSpecs | None, volume_db: float,
) -> bool:
    import av

    try:
        with av.open(path) as container:
            return _copy_source(container, aac_bit_rate(bitrate), loudness, volume_db) is not None
    except (OSError, av.error.FFmpegError):
        return False


@dataclass(frozen=True)
class PacketTake:
    profile: AacTakeProfile
    config: bytes
    packets: tuple[bytes, ...]
    limiter_reduction_db: float = 0.0

    def audio(self) -> np.ndarray:
        """Decode the leveled waveform if this take needs a local rebuild."""
        import av

        decoder = av.CodecContext.create("aac", "r")
        decoder.extradata = self.config
        try:
            frames = [
                frame.to_ndarray()[0] for payload in self.packets for frame in decoder.decode(av.Packet(payload))
            ]
        except av.error.FFmpegError as error:
            raise PacketExportUnavailable(f"AAC take could not be decoded: {error}") from error
        if not frames:
            raise PacketExportUnavailable("AAC take contains no decodable frames")
        data = np.concatenate(frames)[FRAME_SAMPLES:FRAME_SAMPLES + self.profile.samples]
        if len(data) < self.profile.samples:
            raise PacketExportUnavailable("AAC take could not be decoded to its declared duration")
        return data


def _read_take(
        path: str, config: bytes, bitrate: int, loudness: NormalizationSpecs | None, volume_db: float,
) -> PacketTake | None:
    import av

    try:
        with av.open(path) as container:
            source = _copy_source(container, bitrate, loudness, volume_db)
            if source is None:
                return None
            stream, profile, limiter_reduction_db = source
            if stream.codec_context.extradata != config:
                return None
            packets = []
            pts = -FRAME_SAMPLES
            for packet in container.demux(stream):
                if not packet.size:
                    continue
                if (pts >= profile.samples or packet.is_corrupt or packet.pts != pts or packet.dts != pts
                        or packet.duration != min(FRAME_SAMPLES, profile.samples - pts)
                        or packet.time_base != TIME_BASE):
                    return None
                packets.append(bytes(packet))
                pts += FRAME_SAMPLES
            if pts < profile.samples:
                return None
            return PacketTake(profile, config, tuple(packets), limiter_reduction_db)
    except (OSError, av.error.FFmpegError):
        return None


def _encoder(bitrate: int):
    import av

    encoder = av.CodecContext.create("aac", "w")
    encoder.sample_rate = APP_SAMPLE_RATE
    encoder.layout = "mono"
    encoder.format = "fltp"
    encoder.time_base = TIME_BASE
    encoder.bit_rate = bitrate
    encoder.flags |= av.codec.context.Flags.global_header
    encoder.open()
    return encoder


def _encode(encoder, audio: np.ndarray, stopping: Event | None = None):
    import av

    planar = AacWriter.to_planar(audio.reshape(-1, 1))
    for offset in range(0, planar.shape[1], AacWriter.MAX_FRAME_SAMPLES):
        if stopping is not None and stopping.is_set():
            raise AudioWriteError("Interrupted by user")
        frame = av.AudioFrame.from_ndarray(
            planar[:, offset:offset + AacWriter.MAX_FRAME_SAMPLES], format="fltp", layout="mono",
        )
        frame.sample_rate = APP_SAMPLE_RATE
        frame.time_base = TIME_BASE
        frame.pts = offset
        yield from encoder.encode(frame)
    yield from encoder.encode(None)


@dataclass
class _Part:
    audio: PacketTake | np.ndarray
    samples: int

    @property
    def content_samples(self) -> int:
        return self.audio.profile.samples if isinstance(self.audio, PacketTake) else len(self.audio)


@dataclass
class _QueuedGroup:
    start: int
    stop: int
    samples: int
    packets: tuple[bytes, ...] | Future[tuple[bytes, ...]]


class AacPacketExport:
    """Copy compatible packets and encode only the parts requiring waveform work.

    Each independent run begins at a 1024-sample boundary. A copied run
    retains its AAC priming packet, using the preceding silence for that
    packet and for one intervening all-zero packet. Partial final packets
    are padded inside the silence. To keep rounding from accumulating, each
    boundary is rounded against the original cumulative sample position.
    The final duration uses the original sample count.
    """

    def __init__(
            self, dest_path: str, template_path: str, bitrate: str, metadata: dict[str, str] | None,
            *, workers: int = 1, cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        import av

        self._dest_path = dest_path
        self._staging_path = staging_path_for(dest_path)
        self._bitrate = aac_bit_rate(bitrate)
        self._parts: list[_Part] = []
        self._samples = 0
        self._group_start = 0
        self._planned_group_start = 0
        self._content_end = 0
        self._adjustments: dict[int, int] = {}
        self._open = False
        self._workers = min(workers, MAX_PACKET_REBUILD_WORKERS)
        self._cancel_check = cancel_check
        self._stopping = Event()
        self._pool: ThreadPoolExecutor | None = None
        self._queued: deque[_QueuedGroup] = deque()
        self._queued_samples = 0

        encoder = _encoder(self._bitrate)
        self._config = encoder.extradata
        if encoder.frame_size != FRAME_SAMPLES:
            raise PacketExportUnavailable("Unexpected AAC frame size")
        silence = list(_encode(encoder, np.zeros(FRAME_SAMPLES * 2, dtype=np.float32)))
        if len(silence) != 3 or bytes(silence[1]) != bytes(silence[2]):
            raise PacketExportUnavailable("AAC encoder did not produce reusable silence")
        self._silence_packet = bytes(silence[2])

        try:
            with av.open(template_path) as source:
                stream = _audio_stream(source.streams.best("audio"))
                if stream is None or stream.codec_context.extradata != self._config:
                    raise PacketExportUnavailable("AAC take configuration is incompatible")
                self._file = _DiscardableFile(self._staging_path)
                self._open = True
                try:
                    self._container = av.open(
                        self._file, mode="w", format="ipod",
                        options={
                            "movflags": "+faststart", "movie_timescale": str(APP_SAMPLE_RATE), "flush_packets": "0",
                        },
                    )
                    self._stream = self._container.add_stream_from_template(stream)
                    self._stream.time_base = TIME_BASE
                    self._container.metadata.update(metadata or {})
                except BaseException:
                    self.abort()
                    raise
        except (OSError, av.error.FFmpegError) as error:
            raise PacketExportUnavailable(str(error)) from error

    def read_take(self, path: str, loudness: NormalizationSpecs | None, volume_db: float) -> PacketTake | None:
        return _read_take(path, self._config, self._bitrate, loudness, volume_db)

    def append(self, index: int, audio: PacketTake | np.ndarray, samples: int, *, final: bool) -> None:
        """Append a rendered part and commit at a safe silence boundary."""
        self._check_cancel()
        part = _Part(audio, samples)
        if part.content_samples > samples:
            raise ValueError("Rendered audio exceeds its duration")
        if part.content_samples:
            self._content_end = self._samples - self._planned_group_start + part.content_samples
        self._parts.append(part)
        self._samples += samples
        boundary = self._samples
        if final:
            if self._group_start + self._content_end > boundary:
                raise PacketExportUnavailable("Final silence cannot accommodate the last AAC join")
        else:
            boundary = ((self._samples + FRAME_SAMPLES // 2) // FRAME_SAMPLES) * FRAME_SAMPLES
            padded_end = ((self._content_end + FRAME_SAMPLES - 1) // FRAME_SAMPLES) * FRAME_SAMPLES
            if boundary < self._group_start + padded_end + 2 * FRAME_SAMPLES:
                if self._samples - self._planned_group_start >= MAX_PENDING_SAMPLES:
                    raise PacketExportUnavailable("No usable silence for a localized AAC join")
                return

        adjustment = boundary - self._samples
        pause_adjustment = adjustment - (self._group_start - self._planned_group_start)
        if part.samples + pause_adjustment < part.content_samples:
            raise PacketExportUnavailable("An AAC join would exceed the available trailing silence")
        self._commit_group(boundary, final=final)
        self._adjustments[index] = pause_adjustment
        self._group_start = self._samples + adjustment
        self._planned_group_start = self._samples
        self._parts.clear()
        self._content_end = 0

    def _group_packets(self, parts: list[_Part], content_end: int) -> tuple[bytes, ...]:
        import av

        data = np.zeros(max(content_end, 1), dtype=np.float32)
        offset = 0
        for part in parts:
            if self._stopping.is_set():
                raise AudioWriteError("Interrupted by user")
            audio = part.audio.audio() if isinstance(part.audio, PacketTake) else part.audio
            data[offset:offset + len(audio)] = audio
            offset += part.samples
        try:
            encoder = _encoder(self._bitrate)
            return tuple(bytes(packet) for packet in _encode(encoder, data, self._stopping))
        except av.error.FFmpegError as error:
            raise AudioWriteError(f"Couldn't assemble audiobook: {error}") from error

    def _check_cancel(self) -> None:
        if self._cancel_check is not None and self._cancel_check():
            self._stopping.set()
            raise AudioWriteError("Interrupted by user")

    def _commit_group(self, boundary: int, *, final: bool) -> None:
        start = self._group_start - FRAME_SAMPLES
        stop = boundary if final else boundary - FRAME_SAMPLES
        samples = self._samples - self._planned_group_start
        while self._queued:
            first = self._queued[0].packets
            full = len(self._queued) >= 8 * self._workers or self._queued_samples + samples > MAX_QUEUED_SAMPLES
            if isinstance(first, Future) and not first.done() and not full:
                break
            self._drain_one()

        packets: tuple[bytes, ...] | Future[tuple[bytes, ...]]
        if len(self._parts) == 1 and isinstance(self._parts[0].audio, PacketTake):
            packets = self._parts[0].audio.packets
        elif self._workers <= 1:
            packets = self._group_packets(self._parts, self._content_end)
        else:
            if self._pool is None:
                from tts_audiobook_tool.assembly_resources import initialize_assembly_worker

                self._pool = ThreadPoolExecutor(
                    self._workers, thread_name_prefix="audiobook-aac-rebuild", initializer=initialize_assembly_worker,
                )
            packets = self._pool.submit(self._group_packets, self._parts.copy(), self._content_end)

        if isinstance(packets, Future) or self._queued:
            self._queued.append(_QueuedGroup(start, stop, samples, packets))
            self._queued_samples += samples
        else:
            self._write_group(start, stop, packets)

    def _drain_one(self) -> None:
        group = self._queued[0]
        packets = group.packets
        if isinstance(packets, Future):
            while not packets.done():
                self._check_cancel()
                try:
                    packets.result(timeout=0.1)
                except TimeoutError:
                    pass
            self._check_cancel()
            packets = packets.result()
        self._write_group(group.start, group.stop, packets)
        self._queued.popleft()
        self._queued_samples -= group.samples

    def _write_group(self, pts: int, stop: int, packets: Iterable[bytes]) -> None:
        import av

        try:
            for payload in packets:
                if pts >= stop:
                    raise PacketExportUnavailable("An AAC packet would extend past the join")
                self._mux(payload, pts, min(FRAME_SAMPLES, stop - pts))
                pts += FRAME_SAMPLES
            while pts < stop:
                self._mux(self._silence_packet, pts, min(FRAME_SAMPLES, stop - pts))
                pts += FRAME_SAMPLES
        except av.error.FFmpegError as error:
            raise AudioWriteError(f"Couldn't assemble audiobook: {error}") from error

    def _mux(self, payload: bytes, pts: int, duration: int) -> None:
        import av

        packet = av.Packet(payload)
        packet.pts = packet.dts = pts
        packet.time_base = TIME_BASE
        packet.duration = duration
        packet.stream = self._stream
        self._container.mux(packet)

    def sample_adjustments(self) -> dict[int, int]:
        return self._adjustments

    def close(self, chapters: Sequence[Chapter]) -> None:
        try:
            self._check_cancel()
            while self._queued:
                self._drain_one()
            if self._pool is not None:
                self._pool.shutdown()
            if chapters:
                set_mp4_chapters(self._container, chapters, APP_SAMPLE_RATE)
            self._container.close()
            self._file.close()
            self._check_cancel()
            os.replace(self._staging_path, self._dest_path)
        except PacketExportUnavailable:
            self.abort()
            raise
        except Exception as error:
            self.abort()
            raise AudioWriteError(f"Couldn't finalize audiobook: {error}") from error
        self._open = False

    def abort(self) -> None:
        if self._open:
            self._open = False
            try:
                self._stopping.set()
                if self._pool is not None:
                    self._pool.shutdown(cancel_futures=True)
                self._queued.clear()
                self._parts.clear()
                self._file.discard()
                container = getattr(self, "_container", None)
                if container is not None:
                    container.close()
            except Exception:
                pass
            _delete_silently(self._staging_path)
