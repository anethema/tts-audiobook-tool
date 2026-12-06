from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from tts_audiobook_tool import web_render
from tts_audiobook_tool.app_types import Book, BookSection, Sound
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.app_types.validation_result import SkippedResult
from tts_audiobook_tool.generate_util import GenerateUtil
from tts_audiobook_tool.generation_events import BookRenderTelemetry, GenerationProgress, GenerationTimedOut, ModelUnhealthy
from tts_audiobook_tool.model_worker_protocol import (
    GenerationFinished,
    GenerationTerminalStatus,
    GenerationUpdate,
    WorkerCommandFailed,
    WorkerExited,
)
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType
from tts_audiobook_tool.web_backend import BookSession
from tts_audiobook_tool.web_runtime_settings import WebRuntimeSettings, latest_generation_log


@pytest.fixture
def session(monkeypatch, tmp_path):
    model = TtsModelType.require_by_id("breeze_tts_2_local")
    monkeypatch.setattr(web_render, "_detect_model", lambda: model)
    monkeypatch.setattr(web_render, "mark_interactive_main", lambda: None)
    monkeypatch.setattr(web_render.Tts, "_available_local_models", (model,))
    monkeypatch.setattr(web_render.ModelWorker, "is_busy", lambda: False)
    monkeypatch.setattr(web_render.ModelWorker, "drain_events", lambda: [])
    return BookSession(Book([BookSection(phrase_groups=[
        PhraseGroup([Phrase(text, Reason.SENTENCE)]) for text in ("First.", "Second.", "Third.", "Fourth.")
    ])]), str(tmp_path))


def _save_take(state, index, staging_dir="") -> Path:
    time = np.arange(2400, dtype=np.float32) / 24000
    sound = Sound(0.12 * np.sin(2 * np.pi * time * 440), 24000)
    error, filename = GenerateUtil.save_sound_and_timing_json(
        state, state.project.phrase_groups[index], index, SkippedResult(sound, "Mock audio"),
        is_real_time=False, dir_path=staging_dir or None,
    )
    assert not error
    return Path(filename)


def test_rescan_reuses_only_unchanged_takes_and_can_be_cancelled(monkeypatch, tmp_path):
    paths = [tmp_path / name for name in ("first.m4a", "second.m4a")]
    for path in paths:
        path.write_bytes(b"complete")
    project = SimpleNamespace(
        sound_segments_path=tmp_path,
        sound_segments=SimpleNamespace(
            get_best_file_for=lambda index: paths[index].name if paths[index].exists() else "",
            delete_sound_segment_and_sidecars=lambda path: path.unlink(),
        ),
    )
    checked = []
    cancelled = Event()

    def inspect(path):
        checked.append(path)
        return path.read_bytes() == b"complete"

    monkeypatch.setattr(web_render, "_has_complete_audio", inspect)
    verified = {}
    assert web_render._missing_segments(project, range(2), verified, cancelled) == set()
    paths[1].write_bytes(b"incomplete")
    assert web_render._missing_segments(project, range(2), verified, cancelled) == {1}
    assert checked == [*paths, paths[1]]
    assert not paths[1].exists()

    cancelled.set()
    with pytest.raises(web_render.WebRenderError, match="Rendering stopped"):
        web_render._missing_segments(project, range(2), verified, cancelled)


@pytest.mark.parametrize(("batch_size", "resume_batch_size"), [(8, 8), (54, 16)])
def test_timeout_rescans_after_worker_stops_and_assembles_once(monkeypatch, session, batch_size, resume_batch_size):
    requests = []
    pending_saves = []
    exports = []
    telemetry = []
    console = []
    checkpoint_dirs = []

    def submit(*, state, indices, batch_size, guard_first_batch, **_):
        requests.append((indices, batch_size, guard_first_batch))
        checkpoint_dirs.append(state.project.dir_path)
        if len(requests) == 2:
            pending_saves.append((state, 1))
        else:
            for index in indices:
                _save_take(state, index)
        return f"job-{len(requests)}"

    def shutdown():
        state, index = pending_saves.pop()
        _save_take(state, index)

    def export(_state, output, total, _cancel_event):
        assert total == 4
        exports.append(output)
        return str(output)

    events = iter([
        GenerationFinished("job-1", GenerationTerminalStatus.COMPLETED, ""),
        GenerationUpdate("job-2", GenerationProgress(2, 1, 3, (2, 3), eta_seconds=50, saved=0)),
        GenerationUpdate("job-2", GenerationTimedOut(180)),
        GenerationFinished("job-2", GenerationTerminalStatus.ABORTED, ""),
        GenerationFinished("job-3", GenerationTerminalStatus.COMPLETED, ""),
    ])
    monkeypatch.setattr(web_render.ModelWorker, "submit_generation", submit)
    monkeypatch.setattr(web_render.ModelWorker, "get_event", lambda **_: next(events))
    monkeypatch.setattr(web_render.ModelWorker, "shutdown", shutdown)
    monkeypatch.setattr(web_render, "_export_checkpoint", export)
    render_settings = dict(validate_audio=False, batch_size=batch_size)

    assert web_render.render_book(session, {}, last_line=1, auto_concat=False, **render_settings) is None
    output = web_render.render_book(
        session, {}, on_telemetry=telemetry.append, on_console=console.append,
        runtime_settings=WebRuntimeSettings(save_generation_logs=True), **render_settings,
    )

    retry_batch_size = resume_batch_size // 2
    assert requests == [
        ({0}, batch_size, False), ({1, 2, 3}, resume_batch_size, True), ({2, 3}, retry_batch_size, True),
    ]
    assert not pending_saves
    assert len(set(checkpoint_dirs)) == 1
    assert exports == [Path(output)]
    assert telemetry == [
        BookRenderTelemetry(1, 4),
        BookRenderTelemetry(1, 4, eta_seconds=50),
        BookRenderTelemetry(2, 4),
        BookRenderTelemetry(4, 4),
        BookRenderTelemetry(4, 4, assembling=True),
    ]
    console_text = "".join(console)
    generation_log = Path(latest_generation_log(session.project_dir)).read_text(encoding="utf-8")
    assert "Last attempted lines 3-4" in console_text
    assert f"batch size {retry_batch_size}" in generation_log
    if batch_size != resume_batch_size:
        adjustment = f"batch size {resume_batch_size} (requested batch size {batch_size})"
        assert adjustment in console_text
        assert adjustment in generation_log


def test_retry_limit_resets_only_when_more_audio_is_saved(monkeypatch, session):
    requests = []
    shutdowns = []
    console = []

    def submit(*, state, indices, batch_size, guard_first_batch, **_):
        requests.append((indices, batch_size, guard_first_batch))
        if len(requests) == 3:
            _save_take(state, 1)
        return f"job-{len(requests)}"

    events = iter([
        GenerationUpdate("job-1", ModelUnhealthy("TTS model ran out of memory")),
        WorkerExited("job-2", "Worker exited unexpectedly."),
        GenerationUpdate("job-3", ModelUnhealthy("TTS model ran out of memory")),
        GenerationUpdate("job-4", GenerationTimedOut(180)),
        GenerationUpdate("job-5", GenerationProgress(0, 1, 1, (2,), saved=0)),
        WorkerExited("job-5", "Worker exited unexpectedly."),
    ])
    monkeypatch.setattr(web_render.ModelWorker, "submit_generation", submit)
    monkeypatch.setattr(web_render.ModelWorker, "get_event", lambda **_: next(events))
    monkeypatch.setattr(web_render.ModelWorker, "shutdown", lambda: shutdowns.append(len(requests)))
    monkeypatch.setattr(web_render, "_export_checkpoint", lambda *_: pytest.fail("Incomplete audio was exported"))

    with pytest.raises(web_render.WebRenderError, match=r"Last attempted lines 3.*retries without saving more audio"):
        web_render.render_book(session, {}, first_line=2, last_line=3, batch_size=8, validate_audio=False,
                               on_console=console.append)

    assert requests == [
        ({1, 2}, 8, False), ({1, 2}, 4, True), ({1, 2}, 2, True), ({2}, 1, True), ({2}, 1, True),
    ]
    assert shutdowns == [1, 2, 3, 4, 5]
    assert "1 selected line still needs audio (3)." in console[-1]
    assert len(list(Path(session.project_dir).glob("renders/*/segments/*.m4a"))) == 1


def test_regeneration_resumes_complete_staged_takes_and_keeps_the_old_takes_until_publication(monkeypatch, session):
    requests = []
    old_takes = []

    def submit(*, state, indices, is_regen, staging_dir, **_):
        requests.append((indices, staging_dir))
        if not is_regen:
            for index in indices:
                old_takes.append(_save_take(state, index))
        elif len(requests) == 2:
            _save_take(state, 1, staging_dir)
            _save_take(state, 2, staging_dir).write_bytes(b"truncated AAC")
        else:
            assert all(path.is_file() for path in old_takes)
            assert len(list(Path(staging_dir).glob("*.m4a"))) == 1
            _save_take(state, 2, staging_dir)
        return f"job-{len(requests)}"

    events = iter([
        GenerationFinished("job-1", GenerationTerminalStatus.COMPLETED, ""),
        GenerationUpdate("job-2", GenerationTimedOut(180)),
        GenerationFinished("job-3", GenerationTerminalStatus.COMPLETED, ""),
    ])
    monkeypatch.setattr(web_render.ModelWorker, "submit_generation", submit)
    monkeypatch.setattr(web_render.ModelWorker, "get_event", lambda **_: next(events))
    monkeypatch.setattr(web_render.ModelWorker, "shutdown", lambda: None)

    settings = dict(batch_size=4, validate_audio=False, auto_concat=False)
    web_render.render_book(session, {}, **settings)
    web_render.render_book(session, {}, first_line=2, last_line=3, regenerate=True, **settings)

    staging_dir = requests[1][1]
    assert requests == [({0, 1, 2, 3}, ""), ({1, 2}, staging_dir), ({2}, staging_dir)]
    assert staging_dir and not Path(staging_dir).exists()
    published = sorted(path for path in old_takes[0].parent.glob("*.m4a") if " [take " in path.stem)
    assert [path.name[:7] for path in published] == ["[00002]", "[00003]"]


def test_regeneration_keeps_previous_export_when_rollback_cannot_replace_it(monkeypatch, tmp_path):
    output = tmp_path / "audiobook.abr.m4b"
    output.write_bytes(b"previous audiobook")
    segments = tmp_path / "segments"
    segments.mkdir()
    invalidated = []
    project = SimpleNamespace(
        sound_segments_path=segments,
        sound_segments=SimpleNamespace(force_invalidate=lambda: invalidated.append(True)),
    )
    original_replace = Path.replace

    def fail_publication_and_restore(source, destination):
        if source.suffix == ".m4a" or destination == output:
            raise PermissionError("locked file")
        return original_replace(source, destination)

    monkeypatch.setattr(Path, "replace", fail_publication_and_restore)
    with TemporaryDirectory(dir=tmp_path) as staging:
        take = Path(staging) / "new.m4a"
        take.write_bytes(b"new take")
        monkeypatch.setattr(web_render, "_best_staged_takes", lambda *_: {0: take})
        with pytest.raises(web_render.WebRenderError, match="previous export is preserved"):
            web_render._publish_regenerated_takes(project, staging, {0}, output)

    assert invalidated == [True]
    backup, = tmp_path.glob(".audiobook.abr.m4b.*.previous")
    assert backup.read_bytes() == b"previous audiobook"


@pytest.mark.parametrize(("terminal", "cancel", "error"), [
    (WorkerCommandFailed("job", "Invalid worker command"), False, "worker stopped"),
    (GenerationFinished("job", GenerationTerminalStatus.FAILED, "", "CheckpointWriteError: Storage full"),
     False, "Storage full"),
    (GenerationUpdate("job", GenerationTimedOut(180)), True, "Rendering stopped"),
    (GenerationUpdate("job", GenerationTimedOut(180, is_remote=True)), False, "audiobook batch exceeded"),
])
def test_permanent_cancelled_and_remote_failures_do_not_resubmit(monkeypatch, session, terminal, cancel, error):
    submissions = []
    cancel_event = Event()

    def get_event(**_):
        if cancel:
            cancel_event.set()
        return terminal

    monkeypatch.setattr(web_render.ModelWorker, "submit_generation", lambda **_: submissions.append("job") or "job")
    monkeypatch.setattr(web_render.ModelWorker, "get_event", get_event)
    monkeypatch.setattr(web_render.ModelWorker, "shutdown", lambda: None)

    with pytest.raises(web_render.WebRenderError, match=error):
        web_render.render_book(session, {}, validate_audio=False, cancel_event=cancel_event)

    assert submissions == ["job"]
