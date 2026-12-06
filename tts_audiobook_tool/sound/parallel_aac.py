"""Isolated PyAV AAC encoders for the independent groups of a long export."""

from __future__ import annotations

import marshal
import os
import struct
import subprocess
import sys
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from threading import Event, Lock, local

import numpy as np

from tts_audiobook_tool.sound.audio_writers import AudioWriteError, _AacGroupConfig, _AacGroupEncoder


_MODULE = "tts_audiobook_tool.sound.parallel_aac"
_ROOT = Path(__file__).resolve().parents[2]
_REQUEST = struct.Struct("<qI")  # absolute sample position, count of PCM frames
_Packet = tuple[int | None, int | None, int, bool, bytes, list[tuple[str, bytes]]]


class AacGroupProcesses:
    """Reuse one child per I/O thread and exchange one group per pipe request.

    PCM moves through the pipe directly. The much smaller packet batch carries
    payloads and timing back to the parent, which owns the output and muxer.
    """

    @staticmethod
    def supported() -> bool:
        from av import packet

        return (
            hasattr(packet.Packet, "iter_sidedata")
            and hasattr(packet.Packet, "set_sidedata")
            and hasattr(getattr(packet, "PacketSideData", None), "update")
            and hasattr(packet, "packet_sidedata_type_from_literal")
        )

    def __init__(self, config: _AacGroupConfig, stopping: Event) -> None:
        self._command = [
            sys.executable, "-m", _MODULE, str(config.rate), str(config.channels),
            str(config.bit_rate), config.extradata.hex(),
        ]
        self._env = dict(
            os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
            BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
        )
        self._time_base = Fraction(1, config.rate)
        self._stopping = stopping
        self._lock = Lock()
        self._local = local()
        self._children: list[subprocess.Popen[bytes]] = []

    def _child(self) -> subprocess.Popen[bytes]:
        child = getattr(self._local, "child", None)
        if child is None:
            with self._lock:
                if self._stopping.is_set():
                    raise AudioWriteError("Interrupted by user")
                child = subprocess.Popen(
                    self._command, cwd=_ROOT, env=self._env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    start_new_session=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self._children.append(child)
                self._local.child = child
        return child

    def encode(self, data: np.ndarray, start: int) -> list[_Packet]:
        child = self._child()
        assert child.stdin is not None and child.stdout is not None
        try:
            child.stdin.write(_REQUEST.pack(start, len(data)))
            child.stdin.write(memoryview(data).cast("B"))
            child.stdin.flush()
            packets, error = marshal.load(child.stdout)
        except (EOFError, OSError) as err:
            raise AudioWriteError("AAC worker exited before returning encoded audio") from err
        if error is not None:
            raise AudioWriteError(f"AAC worker could not encode audio: {error}")
        return packets

    def unpack(self, packets: list[_Packet]):
        import av
        from av.packet import PacketSideData, packet_sidedata_type_from_literal

        for pts, dts, duration, keyframe, data, side_data in packets:
            packet = av.Packet(data)
            packet.pts = pts
            packet.dts = dts
            packet.duration = duration
            packet.time_base = self._time_base
            packet.is_keyframe = keyframe
            for kind, payload in side_data:
                side = PacketSideData(packet_sidedata_type_from_literal(kind), len(payload))
                side.update(payload)
                packet.set_sidedata(side, move=True)
            yield packet

    def cancel(self) -> None:
        # The writer sets the stop event before this call. Holding the same
        # lock as _child also catches a launch that was already in progress.
        with self._lock:
            for child in self._children:
                with suppress(ProcessLookupError):
                    child.kill()

    def close(self) -> None:
        """Reap the children after the I/O threads have finished."""
        for child in self._children:
            if child.stdin is not None:
                with suppress(OSError):
                    child.stdin.close()
        for child in self._children:
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            finally:
                if child.stdout is not None:
                    child.stdout.close()
        self._children.clear()


def _pack(packet) -> _Packet:
    return (
        packet.pts, packet.dts, packet.duration, packet.is_keyframe, bytes(packet),
        [(side.data_type, bytes(side)) for side in packet.iter_sidedata()],
    )


def _run_worker() -> None:
    from tts_audiobook_tool.assembly_resources import initialize_assembly_worker

    initialize_assembly_worker()
    rate, channels, bit_rate, extradata = sys.argv[1:]
    config = _AacGroupConfig(int(rate), int(channels), int(bit_rate), bytes.fromhex(extradata))
    source, destination = sys.stdin.buffer, sys.stdout.buffer
    while header := source.read(_REQUEST.size):
        if len(header) != _REQUEST.size:
            return
        start, count = _REQUEST.unpack(header)
        pcm = np.empty((count, config.channels), dtype=np.float32)
        if source.readinto(pcm) != pcm.nbytes:
            return
        try:
            encoder = _AacGroupEncoder(config, start)
            packets = [_pack(packet) for packet in encoder.encode(pcm)]
            packets.extend(_pack(packet) for packet in encoder.finish())
            reply = packets, None
        except Exception as error:
            reply = None, f"{type(error).__name__}: {error}"
        marshal.dump(reply, destination)
        destination.flush()


if __name__ == "__main__":
    _run_worker()
