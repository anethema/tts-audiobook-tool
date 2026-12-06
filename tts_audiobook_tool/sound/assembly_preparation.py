"""Bounded, ordered preparation of saved audiobook clips."""

from collections import deque
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
import math
import os
from pathlib import Path
from struct import error as StructError
from threading import Event
from typing import NamedTuple, TypeVar

import psutil
import soundfile
from mutagen import MutagenError
from mutagen.mp4 import MP4

from tts_audiobook_tool.assembly_resources import initialize_assembly_worker
from tts_audiobook_tool.constants import APP_SAMPLE_RATE
from tts_audiobook_tool.sound.sentence_gap_util import SentenceGapUtil


_Result = TypeVar("_Result")
_MIB = 1024**2


def _preparation_budget(workers: int) -> int:
    ceiling = min(768, max(96, 32 * workers)) * _MIB
    try:
        return min(ceiling, psutil.virtual_memory().available // 12)
    except (OSError, psutil.Error):
        return min(ceiling, 256 * _MIB)


class ClipPreparation(NamedTuple):
    duration: float
    bytes_needed: int


def inspect_clip_preparation(path: str, min_sentence_silence: float) -> ClipPreparation | None:
    """Estimate peak working memory from audio headers, before decoding.

    Reserve for the input channels, resampling and DSP scratch arrays, including
    the float64 lookahead limiter. Sentence-gap edits can grow a clip, with at
    most one insertion per non-overlapping quiet run.
    """
    suffix = Path(path).suffix.lower()
    packet_bytes = 0
    try:
        if suffix == ".flac":
            flac = soundfile.info(path)
            if flac.format != "FLAC" or flac.frames <= 0 or flac.samplerate <= 0:
                return None
            frames, rate, channels = flac.frames, flac.samplerate, flac.channels
        elif suffix == ".m4a":
            # MP4's stream header provides the duration without demuxing or decoding packets.
            with open(path, "rb") as source:
                mp4 = MP4(source).info
                if not math.isfinite(mp4.length) or mp4.length <= 0 or mp4.sample_rate <= 0 or mp4.channels <= 0:
                    return None
                frames, rate, channels = math.ceil(mp4.length * mp4.sample_rate), mp4.sample_rate, mp4.channels
                packet_bytes = 2 * os.fstat(source.fileno()).st_size
        else:
            return None
    except (OSError, RuntimeError, ValueError, MutagenError, StructError, OverflowError):
        return None
    growth = max(1.0, min_sentence_silence / SentenceGapUtil.DEFAULT_PARAMS.min_run_s)
    duration = frames / rate
    output_frames = duration * APP_SAMPLE_RATE * growth
    if not math.isfinite(output_frames):
        return None
    input_bytes = frames * (channels + 2) * 4
    return ClipPreparation(
        duration=duration,
        bytes_needed=_MIB // 2 + input_bytes + packet_bytes + math.ceil(output_frames) * 144,
    )


def prepare_in_order(
    indices: Sequence[int],
    prepare: Callable[[int, Callable[[], bool]], _Result],
    estimate_bytes: Callable[[int], int | None],
    interrupted: Callable[[], bool],
    workers: int,
) -> Generator[tuple[int, _Result], None, None]:
    """Run independent clips in threads and yield in export order.

    Unknown or especially large clips run on the caller once earlier jobs
    have drained. Keep the iterator closed on early exit to cancel queued work
    and wait for workers to stop touching source files before returning.
    """
    if not workers or len(indices) < 2:
        for index in indices:
            if interrupted():
                return
            yield index, prepare(index, interrupted)
        return

    stopping = Event()

    def cancelled() -> bool:
        return stopping.is_set() or interrupted()

    if cancelled():
        return
    budget = _preparation_budget(workers)
    pool = ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="audiobook-clip",
        initializer=initialize_assembly_worker,
    )
    positions = iter((index, estimate_bytes(index)) for index in indices)
    queued: deque[tuple[int, int, Future[_Result]]] = deque()
    reserved = 0
    try:
        next_clip = next(positions, None)
        while (queued or next_clip is not None) and not cancelled():
            while next_clip is not None and len(queued) <= workers and not cancelled():
                index, estimate = next_clip
                if estimate is None or estimate > budget:
                    if queued:
                        break
                    yield index, prepare(index, cancelled)
                elif reserved + estimate > budget:
                    break
                else:
                    queued.append((index, estimate, pool.submit(prepare, index, cancelled)))
                    reserved += estimate
                next_clip = next(positions, None)

            if queued and not cancelled():
                index, estimate, future = queued.popleft()
                while not wait((future,), timeout=0.05).done:
                    if cancelled():
                        return
                if cancelled():
                    return
                yield index, future.result()
                reserved -= estimate
                del future
    finally:
        stopping.set()
        pool.shutdown(wait=True, cancel_futures=True)
