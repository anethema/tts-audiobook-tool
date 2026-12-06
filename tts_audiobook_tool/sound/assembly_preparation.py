"""Bounded, ordered preparation of saved audiobook clips."""

from collections import deque
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
import math
from pathlib import Path
from threading import Event
from typing import NamedTuple, TypeVar

import psutil
import soundfile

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


class FlacPreparation(NamedTuple):
    duration: float
    bytes_needed: int


def inspect_flac_preparation(path: str, min_sentence_silence: float) -> FlacPreparation | None:
    """Estimate peak working memory from FLAC frames, before decoding.

    Reserve for the input channels, resampling and DSP scratch arrays, including
    the float64 lookahead limiter. Sentence-gap edits can grow a clip, with at
    most one insertion per non-overlapping quiet run.
    """
    if Path(path).suffix.lower() != ".flac":
        return None
    try:
        info = soundfile.info(path)
    except (OSError, RuntimeError, ValueError):
        return None
    if info.format != "FLAC" or info.frames <= 0 or info.samplerate <= 0:
        return None
    growth = max(1.0, min_sentence_silence / SentenceGapUtil.DEFAULT_PARAMS.min_run_s)
    output_frames = info.frames * APP_SAMPLE_RATE / info.samplerate * growth
    if not math.isfinite(output_frames):
        return None
    input_bytes = info.frames * (info.channels + 2) * 4
    return FlacPreparation(
        duration=info.frames / info.samplerate,
        bytes_needed=_MIB // 2 + input_bytes + math.ceil(output_frames) * 144,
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
