"""Resume the series builder's Whisper windows from private, content-keyed checkpoints."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import closing, suppress
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event

from filelock import FileLock, Timeout

from tts_audiobook_tool.app_types import ConcreteWord, SttConfig, SttVariant, Word
from tts_audiobook_tool.constants_config import ENHANCE_OVERLAP_STITCHING
from tts_audiobook_tool.enhance import enhance_alignment as alignment
from tts_audiobook_tool.stt import FasterWhisperAdapter, MlxWhisperAdapter, Stt, WhisperBackend
from tts_audiobook_tool.system_support.gpu_caps_util import GpuCapsUtil
from tts_audiobook_tool.transcriber import Transcriber
from tts_audiobook_tool.web_analysis_recovery import _private_directory
from tts_audiobook_tool.web_runtime_settings import WebRuntimeSettingsError, load_runtime_settings
from tts_audiobook_tool.web_tools import WebToolsError, _check_cancelled


_CACHE_VERSION = 1
_SAMPLE_RATE = 16000
_WINDOW_FILE_LIMIT = 1024 * 1024
_MAX_WINDOWS = 100_000


@dataclass(frozen=True)
class _WhisperModel:
    path: Path
    variant: str
    config: SttConfig
    mlx: bool
    backend_version: str

    def open(self, config: SttConfig) -> WhisperBackend:
        if self.mlx:
            return MlxWhisperAdapter(str(self.path))
        return FasterWhisperAdapter(
            str(self.path), device=config.device, compute_type=config.compute_type, cpu_threads=4,
        )


def _configured_model() -> _WhisperModel:
    try:
        settings = load_runtime_settings()
    except WebRuntimeSettingsError as exc:
        raise WebToolsError(str(exc)) from exc
    variant = settings.whisper_variant or SttVariant.get_default().id
    mlx = Stt.should_use_mlx_whisper()
    try:
        if mlx:
            from huggingface_hub import snapshot_download

            model_path = Path(snapshot_download(MlxWhisperAdapter.MODEL_MAP[variant], local_files_only=True))
            complete = (model_path / "config.json").is_file() and any(
                (model_path / name).is_file() for name in ("weights.safetensors", "weights.npz")
            )
            library_version = version("mlx-whisper")
        else:
            from faster_whisper.utils import download_model

            model_path = Path(download_model(variant, local_files_only=True))
            complete = all((model_path / name).is_file() for name in ("model.bin", "config.json", "tokenizer.json"))
            library_version = f"{version('faster-whisper')}/{version('ctranslate2')}"
    except Exception as exc:
        raise WebToolsError(f"Whisper {variant} is unavailable in the local model cache. Choose a cached model in Settings.") from exc
    if not complete:
        raise WebToolsError(f"Whisper {variant} is incomplete in the local model cache.")
    choice = SttConfig.from_id(settings.whisper_device or "")
    config = SttConfig.CPU_INT8FLOAT32 if (mlx or settings.force_cpu) else (choice or SttConfig.get_default())
    return _WhisperModel(model_path, variant, config, mlx, library_version)


def _source_stamp(path: Path) -> tuple[int, int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _digest_source(audio: Path, cancel_event: Event | None) -> str:
    digest = sha256()
    with audio.open("rb") as opened:
        while block := opened.read(4 * 1024 * 1024):
            _check_cancelled(cancel_event)
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _WINDOW_FILE_LIMIT:
        return None
    try:
        return json.loads(path.read_bytes())
    except (ValueError, OSError):
        return None


def _save_json(path: Path, value) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".part-", delete=False) as file:
            temporary = Path(file.name)
            json.dump(value, file, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def _window_path(directory: Path, index: int) -> Path:
    return directory / f"{index:06}.json"


def _load_window(path: Path, offset: int, chunk: int) -> list[Word] | None:
    payload = _load_json(path)
    if not isinstance(payload, list):
        return None
    result = []
    try:
        for start, end, word, confidence in payload:
            if (not all(isinstance(value, (int, float)) and isfinite(value) for value in (start, end, confidence))
                    or not offset <= start <= end <= offset + chunk + 0.1
                    or not isinstance(word, str) or not 0 <= confidence <= 1):
                return None
            result.append(ConcreteWord(start, end, word, confidence))
    except (TypeError, ValueError):
        return None
    return result


def _checkpoint_root() -> Path:
    return Path.home() / ".local/share/tts-audiobook-tool/series-transcription"


def _record_windows(
    audio: Path, language: str, model: _WhisperModel, directory: Path, ensure_source, cancel_event,
    on_progress, on_counted_progress, chunk: int, overlap: int,
) -> list[list[Word]]:
    stride = chunk - overlap
    complete = _load_json(directory / "complete.json")
    if type(complete) is int and 1 <= complete <= _MAX_WINDOWS:
        saved = []
        for index in range(complete):
            _check_cancelled(cancel_event)
            words = _load_window(_window_path(directory, index), index * stride, chunk)
            if words is None:
                break
            saved.append(words)
        else:
            if on_progress:
                on_progress(f"Reusing {complete:,} saved Whisper windows")
            return saved

    reusable = sum(path.stem.isdecimal() for path in directory.glob("*.json"))
    if reusable and on_progress:
        on_progress(f"Resuming from {reusable:,} saved Whisper windows")
    config = model.config
    if config is SttConfig.CUDA_FLOAT16 and not GpuCapsUtil.has_ctranslate2_float16_gpu():
        config = SttConfig.CPU_INT8FLOAT32
        if on_progress:
            on_progress("CUDA is unavailable for Whisper. Using the CPU.")
    whisper = None
    duration = None

    def set_duration(value):
        nonlocal duration
        duration = value

    def words_for(window, offset):
        nonlocal whisper
        if whisper is None:
            if on_progress:
                device = "MLX" if model.mlx else ("CUDA" if config.device == "cuda" else "the CPU")
                on_progress(f"Loading cached Whisper {model.variant} on {device}")
            whisper = model.open(config)
        segments, _ = whisper.transcribe(window, language=language if language in whisper.supported_languages else None,
                                         word_timestamps=True)
        return [ConcreteWord(word.start + offset, word.end + offset, word.word, word.probability)
                for word in Transcriber.get_words_from_segments(segments)]

    transcript = []
    windows = alignment._stream_audio_with_overlap(
        str(audio), chunk, overlap, sample_rate=_SAMPLE_RATE,
        cancel_check=cancel_event.is_set if cancel_event is not None else None, on_duration=set_duration,
    )
    with closing(windows):
        for index, window in enumerate(windows):
            _check_cancelled(cancel_event)
            ensure_source()
            offset = index * stride
            path = _window_path(directory, index)
            words = _load_window(path, offset, chunk)
            if words is None:
                try:
                    words = words_for(window, offset)
                except Exception:
                    _check_cancelled(cancel_event)
                    if config is not SttConfig.CUDA_FLOAT16:
                        raise
                    config = SttConfig.CPU_INT8FLOAT32
                    whisper = None
                if whisper is None:
                    if on_progress:
                        on_progress("Whisper could not use CUDA. Retrying this window on the CPU.")
                    words = words_for(window, offset)
                ensure_source()
                _save_json(path, [(word.start, word.end, word.word, word.probability) for word in words])
            transcript.append(words)
            if on_counted_progress and duration:
                completed = min((offset + len(window) / _SAMPLE_RATE) / duration, 1.0)
                on_counted_progress(f"Transcribed {len(transcript):,} Whisper windows", completed)
        _check_cancelled(cancel_event)
    ensure_source()
    _save_json(directory / "complete.json", len(transcript))
    return transcript


def transcribe_series(
    audio: Path, language: str, cancel_event: Event | None, on_progress: Callable[[str], None] | None,
    on_counted_progress: Callable[[str, float], None] | None,
) -> list[Word]:
    """Checkpoint individual windows before stitching overlap, including empty windows."""
    _check_cancelled(cancel_event)
    model = _configured_model()
    chunk, overlap = alignment.TRANSCRIBE_CHUNK_SECONDS, alignment.TRANSCRIBE_OVERLAP_SECONDS
    try:
        stamp = _source_stamp(audio)

        def ensure_source():
            if _source_stamp(audio) != stamp:
                raise WebToolsError("The uploaded audiobook changed during transcription. Upload it again to continue.")

        if on_progress:
            on_progress("Checking the audiobook for saved transcription progress")
        source_hash = _digest_source(audio, cancel_event)
        ensure_source()
        key = sha256(json.dumps((
            _CACHE_VERSION, source_hash, language, model.variant, str(model.path.resolve()), model.backend_version,
            model.config.id, model.mlx, _SAMPLE_RATE, chunk, overlap,
        )).encode("utf-8")).hexdigest()
        root = _checkpoint_root()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory = root / key
        if not _private_directory(root):
            raise WebToolsError("The transcription cache must be a private directory owned by the current user.")
        directory.mkdir(mode=0o700, exist_ok=True)
        if not _private_directory(directory) or (directory / ".lock").is_symlink():
            raise WebToolsError("The saved transcription folder could not be opened safely.")
        with FileLock(directory / ".lock", timeout=0, mode=0o600):
            transcript = _record_windows(audio, language, model, directory, ensure_source, cancel_event,
                                         on_progress, on_counted_progress, chunk, overlap)
            ensure_source()
        _check_cancelled(cancel_event)
    except Timeout as exc:
        raise WebToolsError("This audiobook is already being transcribed with matching settings.") from exc
    except WebToolsError:
        raise
    except Exception as exc:
        _check_cancelled(cancel_event)
        raise WebToolsError("Could not transcribe the audiobook. Completed Whisper windows can be reused when you retry.") from exc

    if ENHANCE_OVERLAP_STITCHING:
        return alignment._stitch_transcripts_by_overlap(transcript, stride=chunk - overlap, overlap=overlap)
    return alignment._stitch_transcripts(transcript)
