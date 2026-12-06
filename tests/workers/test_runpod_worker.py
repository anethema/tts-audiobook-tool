import asyncio
import base64
from dataclasses import asdict, replace
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import av
import numpy as np
import pytest

from tts_audiobook_tool import runpod_worker, web_render
from tts_audiobook_tool.app_types import Book, BookSection, Sound
from tts_audiobook_tool.app_types.book_serialization import book_to_project_text_json_dict
from tts_audiobook_tool.app_types.delivery_cue import DeliveryCue
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.app_types.segment_transcript_data import SegmentTranscriptData
from tts_audiobook_tool.app_types.validation_findings import ValidationFindings
from tts_audiobook_tool.app_types.validation_result import SkippedResult
from tts_audiobook_tool.checkpoint_writer import write_checkpoint
from tts_audiobook_tool.constants import PROJECT_SOUND_SEGMENTS_SUBDIR
from tts_audiobook_tool.generate_util import GenerateUtil
from tts_audiobook_tool.generation_events import BookRenderTelemetry
from tts_audiobook_tool.model_worker_protocol import GenerationFinished, GenerationTerminalStatus
from tts_audiobook_tool.project_support.segment_transcript_util import SegmentTranscriptUtil
from tts_audiobook_tool.project_support.sound_segment_util import SoundSegmentUtil
from tts_audiobook_tool.sound.aac_checkpoint import AacTakeProfile
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType
from tts_audiobook_tool.web_render import RenderVoice


@pytest.fixture
def submit(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNPOD_VOLUME_PATH", str(tmp_path))

    def call(action, job_id=None, **inputs):
        return asyncio.run(runpod_worker.handler({
            "id": job_id,
            "input": {"action": action, "version": runpod_worker.PROTOCOL_VERSION, **inputs},
        }))

    return call


def stage(submit, snapshot, payload):
    archive = gzip.compress(json.dumps(payload, ensure_ascii=False).encode(), mtime=0)
    sha256 = hashlib.sha256(archive).hexdigest()
    midpoint = len(archive) // 2
    parts = (archive[:midpoint], archive[midpoint:])
    for part in (1, 0):
        assert submit("stage", snapshot=snapshot, sha256=sha256, parts=2, part=part,
                      data=base64.b64encode(parts[part]).decode()) == {"snapshot": snapshot, "part": part}
    return sha256


def test_snapshot_checks_digest_and_immutable_identity(submit):
    snapshot = "a" * 32
    sha256 = stage(submit, snapshot, {"example": "Cañón"})
    with pytest.raises(runpod_worker.WorkerInputError, match="different inputs"):
        submit("stage", snapshot=snapshot, sha256="b" * 64, parts=1, part=0, data="YQ==")
    with pytest.raises(runpod_worker.WorkerInputError, match="SHA-256"):
        submit("render", snapshot=snapshot, sha256="b" * 64, token="c" * 32, indices=[0])
    with pytest.raises(runpod_worker.WorkerInputError, match="does not match"):
        submit("stage", snapshot="d" * 32, sha256=sha256, parts=1, part=0, data="YQ==")
    with pytest.raises(runpod_worker.WorkerInputError, match="missing or incomplete"):
        submit("render", snapshot="d" * 32, sha256=sha256, token="c" * 32, indices=[0])


@pytest.mark.parametrize("legacy_first_take", [False, True])
@pytest.mark.no_ffmpeg_exe
def test_worker_resume_collects_original_audio_and_timing(submit, monkeypatch, legacy_first_take):
    cue = DeliveryCue("Quietly and with conviction", before="sighs")
    model_id = "breeze_tts_2_local"
    reader = RenderVoice(name="Narrator", instructions="Steady pace")
    cast = RenderVoice(name="Listener", transcript="Reference words.", pan=0.25,
                       model_instructions=((model_id, "Use a female voice."),))
    voices = []
    for voice, clip in ((reader, None), (cast, "clip")):
        entry = asdict(voice)
        del entry["reference_path"]
        voices.append({**entry, "reference": clip})
    book = Book([BookSection(phrase_groups=[
        PhraseGroup([Phrase("It's quiet.", Reason.SENTENCE)], is_dialog=True, voice_index=1, delivery=cue),
        PhraseGroup([Phrase("He paused.", Reason.SENTENCE)]),
    ])])
    snapshot = "a" * 32
    token = "b" * 32
    digest = stage(submit, snapshot, {
        "book": book_to_project_text_json_dict(book), "language_code": "en", "voices": voices,
        "voice_labels": ["Narrator", "Listener"], "validate_audio": True, "batch_size": 2,
        "references": {"clip": {"name": "reference.wav", "data": "YXVkaW8="}},
        "runtime_settings": {"checkpoint_format": "flac" if legacy_first_take else "aac", "aac_bitrate": "64k"},
    })
    monkeypatch.setattr(runpod_worker, "_require_cuda", lambda *_: "Test GPU")
    monkeypatch.setattr(runpod_worker, "COLLECT_CHUNK_BYTES", 256)
    monkeypatch.setattr(runpod_worker, "COLLECT_BATCH_CHUNK_BYTES", 701)
    monkeypatch.setattr(web_render, "_detect_model", lambda: SimpleNamespace(id=model_id))
    sample_time = np.arange(10_000, dtype=np.float32) / 24_000
    clip = Sound(0.08 * np.sin(2 * np.pi * sample_time * 440), 24_000)
    words = [{"word": "quiet", "start": 0.02, "end": 0.25, "probability": 0.952}]
    transcript = SegmentTranscriptData(
        version=4, type=SegmentTranscriptUtil.TYPE, language_code="en", index_1b=1, source="It's quiet.",
        prompt="(sighs) It's quiet.", transcript="It's quiet.", normalized_source="it's quiet",
        normalized_transcript="it's quiet", timed_phrases=[], transcript_words=words, findings=ValidationFindings(),
    )
    generated = {}

    def render(work, prepared, settings, language, validate, batch, progress, cancel, **options):
        assert prepared.phrase_groups[0].voice_index == 1
        assert prepared.phrase_groups[0].delivery == cue
        assert language == "en" and validate and batch == 2
        assert settings[0] == reader
        assert settings[1].model_instructions == cast.model_instructions
        assert settings[1].pan == 0.25 and settings[1].transcript == "Reference words."
        assert Path(settings[1].reference_path).read_bytes() == b"audio"
        assert options["selected"] == {0, 1} and not options["auto_concat"]
        assert options["runtime_settings"].whisper_device == "cuda_float16"
        assert options["runtime_settings"].aac_bitrate == "64k"
        segments = work / PROJECT_SOUND_SEGMENTS_SUBDIR
        assert segments.is_symlink()
        def take_path(index, suffix=".m4a"):
            text_hash = SoundSegmentUtil.calc_segment_hash(index, prepared.phrase_groups[index].text)
            return segments / f"[{index + 1:05d}] [{text_hash}] [breeze] [none] line{suffix}"

        for index in sorted(options["selected"] - generated.keys()):
            audio = take_path(index, ".flac" if legacy_first_take and index == 0 else ".m4a")
            assert not audio.exists()
            timing = transcript if index == 0 else replace(transcript, index_1b=2, source="He paused.")
            if audio.suffix == ".flac":
                # Simulate a durable pair left by an older worker.
                assert SoundFileUtil.save_flac(clip, str(audio)) == ""
                assert SegmentTranscriptUtil.save(audio.with_suffix(".json"), timing) == ""
            else:
                assert write_checkpoint(audio, clip, timing, "64k") == ""
            generated[index] = audio.resolve()
            if index == 0:
                assert write_checkpoint(take_path(1), clip, None, "64k") == ""
                raise web_render.WebRenderError("Interrupted after one durable checkpoint.")
        options["on_telemetry"](BookRenderTelemetry(2, 2, speed_multiplier=2.5))

    def render_request(job_id, attempt):
        return submit("render", snapshot=snapshot, sha256=digest, token=token, attempt=attempt,
                      indices=[0, 1], job_id=job_id)

    def collect(indices, offset=0):
        return submit("collect", token=token, indices=indices, offset=offset)

    monkeypatch.setattr(web_render, "_render_book_checkpoint", render)
    assert submit("lookup", token=token) == {"token": token, "job_id": None}
    assert collect([0, 1])["missing"] == [0, 1]
    first_attempt, second_attempt = "c" * 32, "d" * 32
    with pytest.raises(web_render.WebRenderError, match="Interrupted"):
        render_request("first-job", first_attempt)
    artifact_manifest = runpod_worker._volume() / "renders" / token / "artifacts.json"
    assert set(json.loads(artifact_manifest.read_bytes())) == {"0"}
    assert submit("lookup", token=token, attempt=first_attempt)["job_id"] == "first-job"
    assert submit("lookup", token=token, attempt=second_attempt)["job_id"] is None
    assert collect([0, 1])["missing"] == [1]
    assert collect([1]) == {"token": token, "index": 1, "missing": True}
    first_bytes = generated[0].read_bytes()

    result = render_request("retried-job", second_attempt)
    assert submit("lookup", token=token, attempt=first_attempt)["job_id"] == "first-job"
    assert submit("lookup", token=token, attempt=second_attempt)["job_id"] == "retried-job"
    assert result["completed"] == [0, 1]
    assert result["benchmark"]["gpu_type"] == "Test GPU"
    assert result["benchmark"]["audio_seconds"] > 0.8
    assert result["benchmark"]["synthesis_speed_multiplier"] == 2.5
    assert generated[0].read_bytes() == first_bytes
    assert generated[1].suffix == ".m4a"
    quarantined = generated[0].parent.parent.glob("incomplete/*/*")
    assert any(path.name == generated[1].name for path in quarantined)

    def unexpected_setup(*_):
        pytest.fail("A completed replay should not initialize CUDA.")

    before = artifact_manifest.stat()
    monkeypatch.setattr(runpod_worker, "_require_cuda", unexpected_setup)
    third_attempt = "e" * 32
    assert render_request("replayed-job", third_attempt)["completed"] == [0, 1]
    assert artifact_manifest.stat().st_mtime_ns == before.st_mtime_ns
    assert submit("lookup", token=token, attempt=third_attempt)["job_id"] == "replayed-job"

    malformed = json.loads(artifact_manifest.read_bytes())
    malformed["1"].pop()
    artifact_manifest.write_text(json.dumps(malformed), encoding="utf-8")

    def repair_artifacts(*_):
        assert not artifact_manifest.exists()
        return "Test GPU"

    monkeypatch.setattr(runpod_worker, "_require_cuda", repair_artifacts)
    assert render_request("repaired-job", "f" * 32)["benchmark"]["gpu_type"] == "Test GPU"
    assert len(json.loads(artifact_manifest.read_bytes())["1"]) == 2

    for indices, limit in (([0], 256), ([0, 1], 701)):
        data = bytearray()
        page = collect(indices)
        metadata = page["files"]
        while True:
            assert page["files"] == metadata
            assert page["offset"] == len(data)
            chunk = base64.b64decode(page["data"])
            assert 0 < len(chunk) <= limit
            data.extend(chunk)
            if len(data) == page["total_size"]:
                break
            page = collect(indices, len(data))
        audio_paths = [generated[index] for index in indices]
        paths = [path for audio in audio_paths for path in (audio, audio.with_suffix(".json"))]
        assert bytes(data) == b"".join(path.read_bytes() for path in paths)
        assert [entry["name"] for entry in metadata] == [path.name for path in paths]
        assert [entry["sha256"] for entry in metadata] == [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        assert json.loads(paths[1].read_bytes())["transcript_words"] == words

    with pytest.raises(runpod_worker.WorkerInputError, match="different inputs or lines"):
        submit("render", snapshot=snapshot, sha256=digest, token=token, indices=[1])


@pytest.mark.no_ffmpeg_exe
def test_native_renderer_reuses_durable_takes_without_persisting_the_project(submit, monkeypatch):
    model = TtsModelType.require_by_id("breeze_tts_2_local")
    monkeypatch.setattr(runpod_worker, "_require_cuda", lambda *_: "Test GPU")
    monkeypatch.setattr(web_render, "_detect_model", lambda: model)
    monkeypatch.setattr(web_render, "mark_interactive_main", lambda: None)
    monkeypatch.setattr(web_render.Tts, "_available_local_models", (model,))
    workspaces = []

    def generate(*, state, indices, **_):
        assert indices == {0}
        workspaces.append(Path(state.project.dir_path))
        group = state.project.phrase_groups[0]
        sound = Sound(np.full(2400, 0.1, dtype=np.float32), 24_000)
        result = SkippedResult(sound, "Validation disabled")
        error, _ = GenerateUtil.save_sound_and_timing_json(state, group, 0, result, is_real_time=False)
        assert not error
        return "model-job"

    monkeypatch.setattr(web_render.ModelWorker, "submit_generation", generate)
    monkeypatch.setattr(web_render.ModelWorker, "get_event", lambda **_: GenerationFinished(
        "model-job", GenerationTerminalStatus.COMPLETED, "",
    ))

    book = Book([BookSection(phrase_groups=[PhraseGroup([Phrase("First line.", Reason.SENTENCE)])])])
    request = {
        "token": "a" * 32, "indices": [0], "voices": [{}], "language_code": "en",
        "validate_audio": False, "book": book_to_project_text_json_dict(book),
        "runtime_settings": {"checkpoint_format": "flac", "aac_bitrate": "64k"},
    }
    assert submit("render", **request)["completed"] == [0]
    assert len(workspaces) == 1 and not workspaces[0].exists()
    assert submit("render", **request)["completed"] == [0]
    assert len(workspaces) == 1
    segments = runpod_worker._volume() / "renders" / request["token"] / PROJECT_SOUND_SEGMENTS_SUBDIR
    next(segments.glob("*.m4a")).unlink()
    assert submit("render", **request)["completed"] == [0]
    assert len(workspaces) == 2
    result = submit("collect", token=request["token"], indices=[0])
    assert result["files"][0]["name"].endswith(".m4a")
    with av.open(BytesIO(base64.b64decode(result["data"]))) as container:
        assert container.streams.audio[0].codec_context.name == "aac"
        profile = AacTakeProfile.from_tags(container.metadata)
        assert profile is not None and profile.bitrate == 64_000


def test_handler_cancellation_signals_render(monkeypatch):
    started = Event()
    stopped = Event()

    def work(_job, cancel):
        started.set()
        if cancel.wait(5):
            stopped.set()

    async def cancel_render():
        task = asyncio.create_task(runpod_worker.handler({}))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(stopped.wait, 5)

    monkeypatch.setattr(runpod_worker, "_handle", work)
    asyncio.run(cancel_render())
