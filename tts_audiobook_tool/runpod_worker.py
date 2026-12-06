"""Runpod Serverless handler for the Breeze audiobook renderer."""
from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import Iterator
from contextlib import contextmanager
import gzip
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import socket
import stat
import tempfile
import threading
from time import monotonic
from typing import TYPE_CHECKING, Any, BinaryIO
from uuid import uuid4
import zlib

from filelock import FileLock, Timeout

if TYPE_CHECKING:
    from tts_audiobook_tool.app_types import SoundSegment
    from tts_audiobook_tool.web_render import RenderVoice


PROTOCOL_VERSION = 1
STAGE_PART_BYTES = 2 * 1024 * 1024
MAX_STAGE_PARTS = 32
MAX_SNAPSHOT_BYTES = 256 * 1024 * 1024
COLLECT_CHUNK_BYTES = 1024 * 1024
COLLECT_BATCH_CHUNK_BYTES = 4 * COLLECT_CHUNK_BYTES
MAX_RENDER_LINES = 256
MAX_INLINE_BYTES = 9_500_000

_TOKEN = re.compile(r"[0-9a-f]{32}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SAFE_SUFFIX = re.compile(r"\.[a-z0-9]{1,8}")
_MODEL_ID = "breeze_tts_2_local"


class WorkerInputError(ValueError):
    """A request rejected by the worker's protocol or configuration checks."""


def _identifier(value: object, pattern: re.Pattern[str], field: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise WorkerInputError(f"Invalid {field}.")
    return value


def _mapping(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise WorkerInputError(f"Invalid {field}.")
    return value


def _integer(value: object, low: int, high: int, field: str) -> int:
    if type(value) is not int or not low <= value <= high:
        raise WorkerInputError(f"Invalid {field}.")
    return value


def _json_bytes(value: object) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError) as error:
        raise WorkerInputError("Invalid job JSON.") from error


def _decode(value: object, limit: int, field: str) -> bytes:
    if not isinstance(value, str) or not value or len(value) > (limit + 2) // 3 * 4:
        raise WorkerInputError(f"Invalid or oversized {field}.")
    try:
        result = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as error:
        raise WorkerInputError(f"Invalid {field} encoding.") from error
    if not result or len(result) > limit:
        raise WorkerInputError(f"Invalid or oversized {field}.")
    return result


@contextmanager
def _atomic_file(path: Path) -> Iterator[BinaryIO]:
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".incoming-", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_bytes(path: Path, data: bytes) -> None:
    with _atomic_file(path) as handle:
        handle.write(data)


def _volume() -> Path:
    volume = Path(os.environ.get("RUNPOD_VOLUME_PATH", "/runpod-volume"))
    if not volume.is_dir():
        raise WorkerInputError("Attach the shared Runpod Network Volume to this worker.")
    root = volume / "audiobook-render-v1"
    root.mkdir(exist_ok=True)
    return root


def _stage(request: dict[str, Any], root: Path) -> dict[str, Any]:
    snapshot = _identifier(request.get("snapshot"), _TOKEN, "snapshot ID")
    digest = _identifier(request.get("sha256"), _SHA256, "snapshot SHA-256")
    parts = _integer(request.get("parts"), 1, MAX_STAGE_PARTS, "snapshot part count")
    part = _integer(request.get("part"), 0, parts - 1, "snapshot part number")
    data = _decode(request.get("data"), STAGE_PART_BYTES, "snapshot part")
    directory = root / "snapshots" / snapshot
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".lock"), timeout=30):
        metadata = directory / "metadata.json"
        expected = {"sha256": digest, "parts": parts}
        if metadata.exists():
            if json.loads(metadata.read_bytes()) != expected:
                raise WorkerInputError("This snapshot ID already belongs to different inputs.")
        else:
            _write_bytes(metadata, _json_bytes(expected))
        archive = directory / "snapshot.json.gz"
        if not archive.is_file():
            pieces = [directory / f"{index}.part" for index in range(parts)]
            target = pieces[part]
            if target.exists() and target.read_bytes() != data:
                raise WorkerInputError("This snapshot part has already been uploaded with different data.")
            if not target.exists():
                _write_bytes(target, data)
            if all(piece.is_file() for piece in pieces):
                checksum = hashlib.sha256()
                with _atomic_file(archive) as destination:
                    for piece in pieces:
                        chunk = piece.read_bytes()
                        checksum.update(chunk)
                        destination.write(chunk)
                    if checksum.hexdigest() != digest:
                        raise WorkerInputError("Snapshot SHA-256 does not match the uploaded parts.")
                for piece in pieces:
                    piece.unlink(missing_ok=True)
    return {"snapshot": snapshot, "part": part}


def _snapshot(request: dict[str, Any], root: Path) -> tuple[dict[str, Any], str]:
    if "snapshot" not in request:
        inputs = {key: value for key, value in request.items() if key not in ("action", "token", "version", "indices")}
        data = _json_bytes(inputs)
        if len(data) > MAX_INLINE_BYTES:
            raise WorkerInputError("This render input exceeds the inline limit. Stage a snapshot first.")
        return inputs, hashlib.sha256(data).hexdigest()

    snapshot = _identifier(request["snapshot"], _TOKEN, "snapshot ID")
    digest = _identifier(request.get("sha256"), _SHA256, "snapshot SHA-256")
    directory = root / "snapshots" / snapshot
    archive = directory / "snapshot.json.gz"
    if not archive.is_file():
        raise WorkerInputError("The staged snapshot is missing or incomplete on this volume.")
    metadata = json.loads((directory / "metadata.json").read_bytes())
    if metadata["sha256"] != digest:
        raise WorkerInputError("The staged snapshot SHA-256 does not match this render request.")
    try:
        with archive.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise WorkerInputError("The staged snapshot is damaged.")
            source.seek(0)
            with gzip.GzipFile(fileobj=source) as expanded:
                data = expanded.read(MAX_SNAPSHOT_BYTES + 1)
        if len(data) > MAX_SNAPSHOT_BYTES:
            raise WorkerInputError("The expanded snapshot exceeds the worker's size limit.")
        inputs = json.loads(data)
    except (OSError, EOFError, UnicodeError, json.JSONDecodeError, RecursionError, zlib.error) as error:
        raise WorkerInputError("The staged snapshot is not valid gzip-compressed JSON.") from error
    return _mapping(inputs, "snapshot"), digest


def _indices(request: dict[str, Any]) -> list[int]:
    indices = request.get("indices")
    if (not isinstance(indices, list) or not 1 <= len(indices) <= MAX_RENDER_LINES
            or any(type(index) is not int or index < 0 for index in indices)
            or len(set(indices)) != len(indices)):
        raise WorkerInputError(f"Choose between 1 and {MAX_RENDER_LINES} unique zero-based line indices.")
    return sorted(indices)


def _references(inputs: dict[str, Any], directory: Path) -> Iterator[RenderVoice]:
    from tts_audiobook_tool.web_render import RenderVoice

    raw_voices = inputs.get("voices")
    if not isinstance(raw_voices, list) or not raw_voices:
        raise WorkerInputError("Choose at least one render voice.")
    references = _mapping(inputs.get("references", {}), "reference audio")
    paths: dict[str, str] = {}
    for voice in raw_voices:
        settings = _mapping(voice, "voice settings").copy()
        if "reference_path" in settings:
            raise WorkerInputError("Render voices must use uploaded reference IDs.")
        reference = settings.pop("reference", None)
        if reference is not None:
            if not isinstance(reference, str) or reference not in references:
                raise WorkerInputError("A render voice uses an unknown reference ID.")
            if reference not in paths:
                blob = _mapping(references[reference], "reference audio")
                name = blob.get("name")
                suffix = Path(name).suffix.lower() if isinstance(name, str) else ""
                if not _SAFE_SUFFIX.fullmatch(suffix):
                    raise WorkerInputError("Reference audio needs a file extension.")
                path = directory / f"voice-{len(paths)}{suffix}"
                path.write_bytes(_decode(blob.get("data"), MAX_SNAPSHOT_BYTES, "reference audio"))
                paths[reference] = str(path)
        try:
            yield RenderVoice(**settings, reference_path=paths.get(reference))
        except TypeError as error:
            raise WorkerInputError("Invalid voice settings.") from error


def _require_cuda(validate_audio: bool, whisper_device: str) -> str:
    import torch

    if not torch.cuda.is_available():
        raise WorkerInputError("This Breeze worker requires an NVIDIA GPU with CUDA available.")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise WorkerInputError("This Breeze worker requires an NVIDIA GPU with native bfloat16 support.")
    if validate_audio and whisper_device == "cuda_float16":
        import ctranslate2

        try:
            supported = ctranslate2.get_supported_compute_types("cuda")
        except RuntimeError as error:
            raise WorkerInputError("CUDA and cuDNN must be available to faster-whisper.") from error
        if "float16" not in supported:
            raise WorkerInputError("Whisper CUDA float16 is unavailable on this GPU.")
    return torch.cuda.get_device_name(0)


def _takes(segments: Path, hashes: dict[str, str]) -> Iterator[tuple[str, Path, SoundSegment]]:
    from tts_audiobook_tool.project_support.sound_segment_util import SOUND_SEGMENT_SUFFIXES, SoundSegmentUtil

    if not segments.is_dir():
        return
    for path in segments.iterdir():
        if path.suffix not in SOUND_SEGMENT_SUFFIXES or path.is_symlink() or not path.is_file():
            continue
        take = SoundSegmentUtil.make_from_file_name(path.name)
        if take is not None and hashes.get(str(take.idx)) == take.hash:
            yield str(take.idx), path, take


def _timing_matches(path: Path, index: str, manifest: dict[str, Any]) -> bool:
    from tts_audiobook_tool.project_support.segment_transcript_util import SegmentTranscriptUtil

    if path.is_symlink() or not path.is_file():
        return False
    try:
        timing = SegmentTranscriptUtil.load(path)
    except (TypeError, ValueError, KeyError, OverflowError):
        return False
    return (not isinstance(timing, str) and timing.index_1b == int(index) + 1
            and timing.language_code == manifest["timing_language"] and timing.source == manifest["spoken_text"][index])


def _move_takes_missing_timing(directory: Path, segments: Path, manifest: dict[str, Any]) -> None:
    from tts_audiobook_tool.project_support.sound_segment_util import get_segment_stt_info_path

    incomplete = directory / "incomplete" / uuid4().hex
    for index, audio, _ in _takes(segments, manifest["indices"]):
        sidecar = get_segment_stt_info_path(audio)
        if not _timing_matches(sidecar, index, manifest):
            incomplete.mkdir(parents=True, exist_ok=True)
            audio.replace(incomplete / audio.name)
            if sidecar.is_file():
                sidecar.replace(incomplete / sidecar.name)


def _artifacts(directory: Path, request: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    from tts_audiobook_tool.constants import PROJECT_SOUND_SEGMENTS_SUBDIR
    from tts_audiobook_tool.project_support.sound_segment_util import get_segment_error_rank, get_segment_stt_info_path
    from tts_audiobook_tool.sound.checkpoint_audio import has_complete_audio

    manifest = directory / "artifacts.json"
    if manifest.is_file():
        return json.loads(manifest.read_bytes())
    segments = directory / PROJECT_SOUND_SEGMENTS_SUBDIR
    candidates: dict[str, list[tuple[int, Path]]] = {}
    for index, path, take in _takes(segments, request["indices"]):
        candidates.setdefault(index, []).append((get_segment_error_rank(take, segments), path))
    artifacts = {}
    for index, takes in candidates.items():
        for _, path in sorted(takes):
            sidecar = get_segment_stt_info_path(path)
            if request.get("timing_language") and not _timing_matches(sidecar, index, request):
                continue
            if not has_complete_audio(path):
                continue
            paths = [path, sidecar] if not sidecar.is_symlink() and sidecar.is_file() else [path]
            files = []
            for file in paths:
                with file.open("rb") as handle:
                    files.append({"name": file.name, "size": file.stat().st_size,
                                  "sha256": hashlib.file_digest(handle, "sha256").hexdigest()})
            artifacts[index] = files
            break
    _write_bytes(manifest, _json_bytes(artifacts))
    return artifacts


def _completed_artifacts(
    path: Path, segments: Path, request: dict[str, Any],
) -> dict[str, list[dict[str, Any]]] | None:
    """Verify a finished attempt's files before acknowledging a replay."""
    from tts_audiobook_tool.project_support.sound_segment_util import (
        SOUND_SEGMENT_SUFFIXES, SoundSegmentUtil, get_segment_stt_info_path,
    )
    from tts_audiobook_tool.sound.checkpoint_audio import has_complete_audio

    try:
        artifacts = json.loads(path.read_bytes())
        if not isinstance(artifacts, dict) or artifacts.keys() != request["indices"].keys():
            return None
        for index, files in artifacts.items():
            if not isinstance(files, list) or not 1 <= len(files) <= 2:
                return None
            audio = Path(files[0]["name"])
            take = SoundSegmentUtil.make_from_file_name(audio.name)
            if (audio.name != files[0]["name"] or audio.suffix not in SOUND_SEGMENT_SUFFIXES or take is None or
                    str(take.idx) != index or take.hash != request["indices"][index]):
                return None
            sidecar = get_segment_stt_info_path(segments / audio)
            if len(files) == 2 and files[1]["name"] != sidecar.name:
                return None
            for artifact in files:
                name = artifact["name"]
                if not isinstance(name, str) or name in {"", ".", ".."} or Path(name).name != name:
                    return None
                artifact_path = segments / name
                if not stat.S_ISREG(artifact_path.lstat().st_mode):
                    return None
                with artifact_path.open("rb") as source:
                    if (os.fstat(source.fileno()).st_size != artifact["size"] or
                            hashlib.file_digest(source, "sha256").hexdigest() != artifact["sha256"]):
                        return None
            if request.get("timing_language") and (len(files) != 2 or not _timing_matches(sidecar, index, request)):
                return None
            if not has_complete_audio(segments / audio):
                return None
        return artifacts
    except (OSError, ValueError, RecursionError, TypeError, KeyError):
        return None


@contextmanager
def _publish_partial_on_error(directory: Path, request: dict[str, Any]) -> Iterator[None]:
    try:
        yield
    except Exception:
        # Let S3 clients recover durable takes after a controlled failure.
        # A killed worker can still require the existing collect fallback.
        try:
            _artifacts(directory, request)
        except Exception as error:
            logging.getLogger(__name__).warning("Could not publish partial render artifacts (%s).", type(error).__name__)
        raise


def _render_result(token, indices, segments, artifacts, started, *, gpu=None, speech_speed=None):
    from tts_audiobook_tool.sound.audio_meta_util import AudioMetaUtil

    audio_seconds = sum(AudioMetaUtil.get_audio_duration(str(segments / files[0]["name"])) or 0.0
                        for files in artifacts.values())
    return {
        "token": token,
        "completed": indices,
        "benchmark": {
            "worker_id": os.environ.get("RUNPOD_POD_ID") or socket.gethostname(),
            "gpu_type": gpu,
            "worker_seconds": round(monotonic() - started, 3),
            "audio_seconds": round(audio_seconds, 3),
            "synthesis_speed_multiplier": speech_speed,
        },
    }


def _receipt(directory: Path, request: dict[str, Any]) -> Path:
    attempt = request.get("attempt")
    if attempt is None:
        return directory / "receipt.json"
    attempt = _identifier(attempt, _TOKEN, "render attempt ID")
    return directory / f"receipt-{attempt}.json"


def _render(
    request: dict[str, Any], root: Path, token: str, cancel: threading.Event, job_id: object,
) -> dict[str, Any]:
    directory = root / "renders" / token
    directory.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    with FileLock(str(directory / ".lock"), timeout=0):
        receipt = _receipt(directory, request)
        if isinstance(job_id, str) and job_id:
            _write_bytes(receipt, _json_bytes(job_id))
        return _render_locked(request, root, directory, token, cancel, started)


def _render_locked(
    request: dict[str, Any], root: Path, directory: Path, token: str, cancel: threading.Event, started: float,
) -> dict[str, Any]:
    from tts_audiobook_tool.app_types import Strictness, SttConfig
    from tts_audiobook_tool.app_types.book_serialization import BOOK_FORMAT, book_from_project_text_json_dict
    from tts_audiobook_tool.constants_config import (
        PROJECT_BATCH_SIZE_DEFAULT, PROJECT_BATCH_SIZE_MAX, PROJECT_MAX_RETRIES_DEFAULT,
        PROJECT_MAX_RETRIES_MAX, PROJECT_MAX_RETRIES_MIN,
    )
    from tts_audiobook_tool.constants import PROJECT_SOUND_SEGMENTS_SUBDIR
    from tts_audiobook_tool.generation_events import BookRenderTelemetry
    from tts_audiobook_tool.project_support.sound_segment_util import SoundSegmentUtil
    from tts_audiobook_tool.text_ops.language_util import is_validation_supported
    from tts_audiobook_tool.web_render import (
        _check_cancelled, _detect_model, _render_book_checkpoint, _render_job, _validated_model_options,
    )
    from tts_audiobook_tool.web_runtime_settings import WebRuntimeSettings

    _check_cancelled(cancel)
    indices = _indices(request)
    inputs, digest = _snapshot(request, root)
    raw_book = _mapping(inputs.get("book"), "book")
    if raw_book.get("format") != BOOK_FORMAT:
        raise WorkerInputError("The worker requires a current prepared book snapshot.")
    book = book_from_project_text_json_dict(raw_book)
    if isinstance(book, str):
        raise WorkerInputError("The prepared book could not be read.")
    if indices[-1] >= len(book.phrase_groups):
        raise WorkerInputError("A selected line is outside the prepared book.")

    language = inputs.get("language_code")
    validate_audio = inputs.get("validate_audio", True)
    if not isinstance(language, str) or not language.strip() or type(validate_audio) is not bool:
        raise WorkerInputError("Choose a valid render language and validation setting.")
    if validate_audio and not is_validation_supported(language):
        raise WorkerInputError("Whisper validation is unavailable for the selected book language.")
    batch_size = _integer(inputs.get("batch_size", PROJECT_BATCH_SIZE_DEFAULT), 1, PROJECT_BATCH_SIZE_MAX, "batch size")
    max_retries = _integer(inputs.get("max_retries", PROJECT_MAX_RETRIES_DEFAULT),
                           PROJECT_MAX_RETRIES_MIN, PROJECT_MAX_RETRIES_MAX, "retry count")
    tolerance = Strictness.get_by_id(inputs.get("strictness"))
    if inputs.get("strictness") is not None and tolerance is None:
        raise WorkerInputError("Choose a valid word error tolerance.")
    substitutions = _mapping(inputs.get("word_substitutions", {}), "word substitutions")
    if any(not isinstance(value, str) for value in substitutions.values()):
        raise WorkerInputError("Word substitutions must contain text.")

    options = _mapping(inputs.get("model_options", {}), "model options")
    if options.get("lora_target"):
        raise WorkerInputError("This endpoint does not accept job-supplied LoRA adapters.")
    options = _validated_model_options(_MODEL_ID, options)
    runtime = _mapping(inputs.get("runtime_settings", {}), "runtime settings").copy()
    if runtime.get("force_cpu", False) is not False:
        raise WorkerInputError("Breeze runs on CUDA on this endpoint.")
    runtime["whisper_device"] = runtime.get("whisper_device") or SttConfig.CUDA_FLOAT16.id
    try:
        settings = WebRuntimeSettings(**runtime)
    except TypeError as error:
        raise WorkerInputError("Invalid runtime settings.") from error

    hashes = {str(index): SoundSegmentUtil.calc_segment_hash(index, book.phrase_groups[index].text) for index in indices}
    manifest = {"input_sha256": digest, "indices": hashes}
    if validate_audio:
        manifest["timing_language"] = language
        manifest["spoken_text"] = {str(index): book.phrase_groups[index].spoken_text(language) for index in indices}
    record = directory / "request.json"
    if record.is_file():
        if json.loads(record.read_bytes()) != manifest:
            raise WorkerInputError("This render token already belongs to different inputs or lines.")
    else:
        _write_bytes(record, _json_bytes(manifest))

    segments = directory / PROJECT_SOUND_SEGMENTS_SUBDIR
    artifact_manifest = directory / "artifacts.json"
    cached = _completed_artifacts(artifact_manifest, segments, manifest)
    if cached is not None:
        return _render_result(token, indices, segments, cached, started)
    artifact_manifest.unlink(missing_ok=True)

    speech_speed = None

    def report_telemetry(update: BookRenderTelemetry) -> None:
        nonlocal speech_speed
        speech_speed = update.speed_multiplier

    segments.mkdir(exist_ok=True)
    with (
        _publish_partial_on_error(directory, manifest),
        tempfile.TemporaryDirectory(prefix="audiobook-runpod-") as temporary,
    ):
        if validate_audio:
            _move_takes_missing_timing(directory, segments, manifest)
        workspace = Path(temporary)
        # Each shard needs the full native book and prepared cast while rendering.
        # Only its checkpoint audio and timing are kept on the shared volume.
        (workspace / PROJECT_SOUND_SEGMENTS_SUBDIR).symlink_to(segments.resolve(), target_is_directory=True)
        voices = list(_references(inputs, workspace))
        labels = inputs.get("voice_labels")
        if labels is not None and (not isinstance(labels, list) or len(labels) != len(voices)
                                   or any(not isinstance(label, str) for label in labels)):
            raise WorkerInputError("Invalid render voice labels.")
        if any(not 0 <= (group.voice_index or 0) < len(voices) for group in book.phrase_groups):
            raise WorkerInputError("A book line has an unknown voice assigned.")
        if labels is None:
            labels = [voice.name or f"Voice {index + 1}" for index, voice in enumerate(voices)]
        _check_cancelled(cancel)
        gpu = _require_cuda(validate_audio, settings.whisper_device or "")
        if validate_audio and settings.whisper_variant is not None:
            from faster_whisper.utils import download_model

            # The shared renderer checks explicit selections in the local cache.
            download_model(settings.whisper_variant)
        with _render_job(cancel):
            model = _detect_model()
            if model.id != _MODEL_ID:
                raise WorkerInputError("The worker image must contain the Breeze TTS 2 environment.")
            _render_book_checkpoint(
                workspace, book, voices, language, validate_audio, batch_size, None, cancel,
                model=model, model_options=options, word_substitutions=substitutions, selected=set(indices),
                regenerate=False, auto_concat=False, strictness=tolerance, max_retries=max_retries,
                runtime_settings=settings, voice_labels=labels, on_telemetry=report_telemetry,
                on_checkpoint_progress=None,
            )

    artifacts = _artifacts(directory, manifest)
    if len(artifacts) != len(indices):
        raise WorkerInputError("The worker did not produce all requested audio checkpoints and timing files.")
    return _render_result(token, indices, segments, artifacts, started, gpu=gpu, speech_speed=speech_speed)


def _collect(request: dict[str, Any], root: Path, token: str) -> dict[str, Any]:
    from tts_audiobook_tool.constants import PROJECT_SOUND_SEGMENTS_SUBDIR

    indices = _indices(request)
    single = len(indices) == 1
    directory = root / "renders" / token
    record = directory / "request.json"
    if directory.is_dir():
        with FileLock(str(directory / ".lock"), timeout=0):
            artifacts = _artifacts(directory, json.loads(record.read_bytes())) if record.is_file() else {}
            return _collect_bytes(request, token, indices, single, directory / PROJECT_SOUND_SEGMENTS_SUBDIR, artifacts)
    return _collect_bytes(request, token, indices, single, directory / PROJECT_SOUND_SEGMENTS_SUBDIR, {})


def _collect_bytes(
    request: dict[str, Any], token: str, indices: list[int], single: bool,
    segments: Path, artifacts: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    missing = [index for index in indices if str(index) not in artifacts]
    if single and missing:
        return {"token": token, "index": indices[0], "missing": True}
    identity = {"index": indices[0]} if single else {"indices": indices, "missing": missing}
    files = [dict(file) if single else {"index": index, **file}
             for index in indices for file in artifacts.get(str(index), [])]
    total = sum(file["size"] for file in files)
    offset = _integer(request.get("offset", 0), 0, max(0, total - 1), "collect offset")
    limit = COLLECT_CHUNK_BYTES if single else COLLECT_BATCH_CHUNK_BYTES
    remaining = offset
    chunk = bytearray()
    for file in files:
        size = file["size"]
        if remaining < size:
            with (segments / file["name"]).open("rb") as handle:
                handle.seek(remaining)
                chunk.extend(handle.read(limit - len(chunk)))
            if len(chunk) == limit:
                break
        remaining = max(0, remaining - size)
    return {"token": token, **identity, "files": files, "data": base64.b64encode(chunk).decode("ascii"),
            "offset": offset, "total_size": total}


def _handle(job: dict[str, Any], cancel: threading.Event) -> dict[str, Any]:
    request = _mapping(_mapping(job, "job").get("input"), "job input")
    if type(request.get("version")) is not int or request["version"] != PROTOCOL_VERSION:
        raise WorkerInputError("Unsupported audiobook worker protocol version.")
    action = request.get("action")
    try:
        if action == "stage":
            return _stage(request, _volume())
        token = _identifier(request.get("token"), _TOKEN, "render token")
        if action == "render":
            return _render(request, _volume(), token, cancel, job.get("id"))
        if action == "collect":
            return _collect(request, _volume(), token)
        if action == "lookup":
            receipt = _receipt(_volume() / "renders" / token, request)
            return {"token": token, "job_id": json.loads(receipt.read_bytes()) if receipt.is_file() else None}
    except Timeout as error:
        raise WorkerInputError("This request is busy. Wait for the current job to finish.") from error
    raise WorkerInputError("Choose a stage, render, collect, or lookup action.")


async def handler(job: dict[str, Any]) -> dict[str, Any]:
    """Propagate platform cancellation to the renderer and keep written takes."""
    cancel = threading.Event()
    try:
        return await asyncio.to_thread(_handle, job, cancel)
    except asyncio.CancelledError:
        cancel.set()
        raise


def main() -> None:
    os.environ.setdefault("RUNPOD_LOG_LEVEL", "INFO")
    import runpod

    runpod.serverless.start({"handler": handler})


if __name__ == "__main__":
    main()
