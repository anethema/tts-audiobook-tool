"""Queue a cast Breeze render on Runpod and assemble its native checkpoints locally."""
from __future__ import annotations

import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
from threading import Lock
import time
from types import SimpleNamespace
from uuid import uuid4
from weakref import WeakKeyDictionary

from filelock import FileLock, Timeout

from tts_audiobook_tool.app_types import Strictness
from tts_audiobook_tool.app_types.book_serialization import book_to_project_text_json_dict
from tts_audiobook_tool.constants_config import (
    PROJECT_BATCH_SIZE_DEFAULT, PROJECT_BATCH_SIZE_MAX, PROJECT_MAX_RETRIES_DEFAULT,
    PROJECT_MAX_RETRIES_MAX, PROJECT_MAX_RETRIES_MIN,
)
from tts_audiobook_tool.generation_events import BookRenderTelemetry
from tts_audiobook_tool.tts_models.breeze_base_model import BreezeBaseModel
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType
from tts_audiobook_tool.web_api_keys import StoredApiKeyError
from tts_audiobook_tool.web_book_outputs import _open_render_project
from tts_audiobook_tool.web_analysis_recovery import book_key
from tts_audiobook_tool.web_render import (
    _automatic_export_matches, _cast_book, _cast_voice_labels, _checkpoint_id, _export_checkpoint,
    _project_state, _validated_model_options,
)
from tts_audiobook_tool.web_runpod_client import (
    JOB_TTL_SECONDS, MAX_PARALLEL_SUBMISSIONS, RunpodClient, RunpodError, SubmissionRejected, check_runpod_connection,
    validate_job_id,
)
from tts_audiobook_tool.web_runpod_collect import collect_shard, complete_line
from tts_audiobook_tool.web_runpod_manifest import (
    describe, latest, manifest, phase, progress, render_directory, root, safe_child,
)
from tts_audiobook_tool.web_runpod_s3 import RunpodS3Storage
from tts_audiobook_tool.web_runpod_s3_settings import load_s3_credentials
from tts_audiobook_tool.web_runpod_setup import discover_network_volume
from tts_audiobook_tool.web_runtime_settings import WebRuntimeSettings


_PART_SIZE = 2 * 1024**2
_ACTIVE = {"submitting", "running"}
_MORE_LINES_NEEDED = "range complete. More lines need audio for export"
_FINISHED_WITHOUT_EXPORT = {"complete", _MORE_LINES_NEEDED}
_TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT", "EXPIRED"}
_BUSY = {"IN_QUEUE", "IN_PROGRESS"}
_S3_POLL_BATCH = 32
_S3_POLL_WORKERS = 8
_CANCEL_WORKERS = 8
_S3_VOLUME_CACHE_SECONDS = 120
_s3_volumes = OrderedDict()
_s3_volumes_lock = Lock()
_book_revisions = WeakKeyDictionary()


def _source_key(session):
    # BookSession revisions are immutable and identity-based. Avoid serializing
    # an entire audiobook on each queue poll.
    if session not in _book_revisions:
        _book_revisions[session] = book_key(session.book, None)
    return _book_revisions[session]


def _check_revision(session, plan):
    if _source_key(session) != plan["source"]:
        raise RunpodError("This Runpod render belongs to an earlier book revision. Reopen that revision to collect it.")


def _wire_snapshot(book, references, labels, settings):
    voices, blobs, paths = [], {}, {}
    raw_size = 0
    for reference in references:
        voice = asdict(reference)
        path = voice.pop("reference_path")
        if path and path not in paths:
            source = Path(path)
            if source.stat().st_size > 64 * 1024**2:
                raise RunpodError("The voice sample is too large for the Runpod snapshot.")
            data = source.read_bytes()
            key = hashlib.sha256(data).hexdigest()
            paths[path] = key
            if key not in blobs:
                raw_size += len(data)
                if raw_size > 190 * 1024**2:
                    raise RunpodError("The voice samples exceed the Runpod snapshot limit.")
                blobs[key] = {"name": "reference" + source.suffix.lower(), "data": base64.b64encode(data).decode("ascii")}
        voice["reference"] = paths.get(path)
        voices.append(voice)
    payload = {**settings, "book": book_to_project_text_json_dict(book), "voices": voices,
               "references": blobs, "voice_labels": labels}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    if len(encoded) > 256 * 1024**2:
        raise RunpodError("The book and cast exceed the Runpod snapshot limit.")
    packed = gzip.compress(encoded, compresslevel=3, mtime=0)
    if len(packed) > 32 * _PART_SIZE:
        raise RunpodError("The compressed book and cast exceed 64 MiB. Shorten the reference samples.")
    return packed


@contextmanager
def _render_lock(work):
    try:
        with FileLock(str(safe_child(work, ".render.lock")), timeout=0):
            yield
    except Timeout:
        raise RunpodError("This audiobook render is busy.") from None


def _get_plan(db, client=None):
    plan = latest(db)
    if plan is None:
        raise RunpodError("This project has no saved Runpod render.")
    if client and plan["endpoint"] != client.endpoint_id:
        raise RunpodError("Select the endpoint saved with this Runpod render.")
    return plan


def _s3_volume(endpoint_id, api_key):
    cache_key = endpoint_id, hashlib.sha256(api_key.encode()).digest()
    with _s3_volumes_lock:
        binding = _s3_volumes.pop(cache_key, None)
        if binding and binding[0] > time.monotonic():
            _s3_volumes[cache_key] = binding
            return binding[1]
    try:
        volume = discover_network_volume(endpoint_id, api_key)
    except RunpodError as error:
        raise RunpodError(f"Could not verify the Runpod volume for direct S3 collection. {error}") from None
    with _s3_volumes_lock:
        _s3_volumes[cache_key] = (time.monotonic() + _S3_VOLUME_CACHE_SECONDS, volume)
        if len(_s3_volumes) > 16:
            _s3_volumes.popitem(last=False)
    return volume


@contextmanager
def _collection_storage(client, api_key):
    try:
        credentials = load_s3_credentials(client.endpoint_id)
    except StoredApiKeyError as error:
        raise RunpodError(f"Could not load Runpod S3 credentials. {error}") from None
    if credentials is None:
        yield None
        return
    region, volume_id = _s3_volume(client.endpoint_id, api_key.strip())
    with RunpodS3Storage(region, volume_id, *credentials) as storage:
        yield storage


def _notify(db, plan, callback, *, assembling=False):
    if callback:
        callback(BookRenderTelemetry(*progress(db, plan), assembling=assembling))


def runpod_render_status(session) -> str:
    with manifest(session) as db:
        plan = latest(db)
        return describe(db, plan) if plan else ""


def runpod_render_active(session) -> bool:
    with manifest(session) as db:
        plan = latest(db)
        return bool(plan and plan["phase"] in _ACTIVE)


def start_runpod_render(
    session, voices, *, endpoint_id, api_key, max_in_flight=2, language_code=None, validate_audio=True,
    batch_size=PROJECT_BATCH_SIZE_DEFAULT, model_options=None, first_line=1, last_line=None,
    regenerate=False, auto_concat=True, strictness=None, max_retries=PROJECT_MAX_RETRIES_DEFAULT,
    runtime_settings=None, performance_cues=False, character_voices=False, on_telemetry=None, cancel_event=None,
    on_status=None,
) -> str:
    client = RunpodClient(endpoint_id, api_key)
    runtime = runtime_settings or WebRuntimeSettings()
    if runtime.force_cpu:
        raise RunpodError("Turn off Force CPU to render Breeze on a Runpod GPU.")
    count = len(session.book.phrase_groups)
    last_line = count if last_line is None else last_line
    if type(first_line) is not int or type(last_line) is not int or not 1 <= first_line <= last_line <= count:
        raise RunpodError(f"Choose a line range from 1 to {count}.")
    if type(max_in_flight) is not int or not 1 <= max_in_flight <= MAX_PARALLEL_SUBMISSIONS:
        raise RunpodError(f"Choose 1–{MAX_PARALLEL_SUBMISSIONS} parallel submissions.")
    if type(batch_size) is not int or not 1 <= batch_size <= PROJECT_BATCH_SIZE_MAX:
        raise RunpodError(f"Choose a batch size from 1 to {PROJECT_BATCH_SIZE_MAX}.")
    if type(max_retries) is not int or not PROJECT_MAX_RETRIES_MIN <= max_retries <= PROJECT_MAX_RETRIES_MAX:
        raise RunpodError("Choose a valid validation retry count.")
    if any(type(b) is not bool for b in (validate_audio, regenerate, auto_concat, performance_cues, character_voices)):
        raise RunpodError("Choose valid Runpod generation settings.")
    tolerance = Strictness.get_by_id(strictness)
    if strictness is not None and tolerance is None:
        raise RunpodError("Choose a supported word error tolerance.")
    model = TtsModelType.require_by_id(BreezeBaseModel.INFO.id)
    options = _validated_model_options(model.id, model_options)
    if options.get("lora_target"):
        raise RunpodError("Remove the LoRA adapter to use the Runpod Breeze worker.")
    language = language_code or session.language_code
    if validate_audio:
        from tts_audiobook_tool.text_ops.language_util import is_validation_supported
        if not is_validation_supported(language):
            raise RunpodError("Whisper validation is unavailable for this language. Turn validation off to render.")
    book, references = _cast_book(session, voices, performance_cues=performance_cues, character_voices=character_voices)
    labels = _cast_voice_labels(session, voices, references)
    checkpoint = _checkpoint_id(
        book, references, model.id, language, validate_audio, batch_size, model_options=options,
        word_substitutions=session.word_substitutions, strictness=tolerance, max_retries=max_retries,
        runtime_settings=runtime, voice_labels=labels,
    )
    selection = range(first_line - 1, last_line)
    config = {
        "checkpoint": checkpoint, "endpoint": client.endpoint_id, "first": first_line, "last": last_line,
        "source": _source_key(session),
        "regenerate": regenerate, "auto_concat": auto_concat, "runtime": asdict(runtime), "validate_audio": validate_audio,
    }
    with manifest(session, write=True) as db:
        previous = latest(db)
        if previous and previous["phase"] in _ACTIVE | {"incomplete", "stopping", "awaiting receipt"}:
            if (previous["phase"] in _ACTIVE
                    and all(config[k] == previous[k] for k in config if k != "runtime")
                    and WebRuntimeSettings(**previous["runtime"]) == runtime):
                _notify(db, previous, on_telemetry)
                return describe(db, previous)
            raise RunpodError("Resume or cancel the saved Runpod render before starting another.")
        work = render_directory(session, config)
        work.mkdir(parents=True, exist_ok=True)
        with _render_lock(work), _project_state(
            work, language, references, book, model=model, model_options=options, validate_audio=validate_audio,
            word_substitutions=session.word_substitutions, generation_indices=selection, strictness=tolerance,
            max_retries=max_retries, runtime_settings=runtime, voice_labels=labels, external_generation=True,
        ) as state:
            missing = [i for i in selection if regenerate or not complete_line(state.project, i, validated=validate_audio)]
        snapshot = uuid4().hex
        digest = ""
        if missing:
            with _collection_storage(client, api_key) as storage:
                if storage is not None:
                    storage.check_access(cancel_event=cancel_event)
            # Deployed workers can still require this field to select AAC.
            worker_runtime = {**config["runtime"], "checkpoint_format": "aac"}
            settings = {"language_code": language, "validate_audio": validate_audio, "batch_size": batch_size,
                        "model_options": options, "word_substitutions": session.word_substitutions,
                        "strictness": strictness, "max_retries": max_retries, "runtime_settings": worker_runtime}
            packed = _wire_snapshot(book, references, labels, settings)
            digest = hashlib.sha256(packed).hexdigest()
            safe_child(root(session), f"{snapshot}.gz").write_bytes(packed)
        config.update(snapshot=snapshot, sha256=digest, total=len(selection), reused=len(selection) - len(missing),
                      max_in_flight=max_in_flight)
        shard_size = min(256, max(32, batch_size * 4))
        with db:
            pid = db.execute("INSERT INTO plans(config,phase) VALUES(?, 'submitting')", (json.dumps(config),)).lastrowid
            db.executemany("INSERT INTO shards(plan,token,lines) VALUES(?,?,?)", (
                (pid, uuid4().hex, json.dumps(missing[n:n+shard_size])) for n in range(0, len(missing), shard_size)
            ))
        plan = latest(db)
        _submit(session, db, plan, client, cancel_event, on_status=on_status)
        _notify(db, plan, on_telemetry)
        return describe(db, plan)


def _cancelled(event):
    return event is not None and event.is_set()


def _stage_snapshot(session, db, plan, client, cancel_event, on_status):
    packed = safe_child(root(session), f"{plan['snapshot']}.gz").read_bytes()
    if hashlib.sha256(packed).hexdigest() != plan["sha256"]:
        raise RunpodError("The local Runpod book snapshot failed verification.")
    parts = (len(packed) + _PART_SIZE - 1) // _PART_SIZE
    for part in range(parts):
        if _cancelled(cancel_event):
            return
        saved = db.execute("SELECT * FROM staging WHERE plan=? AND part=?", (plan["id"], part)).fetchone()
        if saved and saved["acknowledged"]:
            continue

        def remember_job(job_id):
            with db:
                if job_id is None:
                    db.execute("DELETE FROM staging WHERE plan=? AND part=?", (plan["id"], part))
                else:
                    db.execute("INSERT OR REPLACE INTO staging(plan,part,job_id) VALUES (?,?,?)",
                               (plan["id"], part, job_id))

        payload = {"version": 1, "action": "stage", "snapshot": plan["snapshot"], "sha256": plan["sha256"],
                   "part": part, "parts": parts,
                   "data": base64.b64encode(packed[part*_PART_SIZE:(part+1)*_PART_SIZE]).decode("ascii")}
        reply = client.invoke(payload, cancel_event=cancel_event, on_status=on_status,
                              stage_job_id=saved["job_id"] if saved else None, on_stage_job=remember_job)
        if reply.get("snapshot") != plan["snapshot"] or type(reply.get("part")) is not int or reply["part"] != part:
            remember_job(None)
            raise RunpodError("The Runpod worker did not acknowledge the book snapshot.")
        with db:
            db.execute(
                "INSERT INTO staging(plan,part,acknowledged) VALUES (?,?,1) "
                "ON CONFLICT(plan,part) DO UPDATE SET acknowledged=1", (plan["id"], part),
            )
    with db:
        db.execute("UPDATE plans SET staged=1 WHERE id=?", (plan["id"],))
    plan["staged"] = 1


def _submit(session, db, plan, client, cancel_event=None, *, on_status=None):
    if plan["sha256"] and not plan["staged"]:
        _stage_snapshot(session, db, plan, client, cancel_event, on_status)

    with ThreadPoolExecutor(max_workers=plan["max_in_flight"]) as pool:
        while not _cancelled(cancel_event):
            rows = db.execute("SELECT * FROM shards WHERE plan=? AND state='pending' LIMIT ?",
                              (plan["id"], plan["max_in_flight"])).fetchall()
            if not rows:
                phase(db, plan, "running")
                return
            futures = {}
            for row in rows:
                # Commit intent before POST. A process crash between acceptance
                # and saving the ID must trigger receipt lookup, never auto-replay.
                attempt = uuid4().hex
                with db:
                    db.execute("UPDATE shards SET state='uncertain', submitted=?, attempt=?, job_id=NULL WHERE token=?",
                               (time.time(), attempt, row["token"]))
                future = pool.submit(client.submit, {"version": 1, "action": "render", "snapshot": plan["snapshot"],
                                     "sha256": plan["sha256"], "token": row["token"], "attempt": attempt,
                                     "indices": json.loads(row["lines"])})
                futures[future] = row["token"]
            error = None
            for future in as_completed(futures):
                token = futures[future]
                try:
                    job_id = future.result()
                except SubmissionRejected as exc:
                    with db:
                        db.execute("UPDATE shards SET state='pending' WHERE token=?", (token,))
                    error = exc
                except RunpodError as exc:
                    error = exc
                else:
                    with db:
                        db.execute("UPDATE shards SET state='submitted', job_id=? WHERE token=?", (job_id, token))
            if error:
                raise error


def _receipt(client, row, *, storage=None, cancel_event=None):
    if storage is not None:
        return storage.read_receipt(row["token"], row["attempt"], cancel_event=cancel_event)
    result = client.invoke({"version": 1, "action": "lookup", "token": row["token"], "attempt": row["attempt"]},
                           cancel_event=cancel_event)
    if result.get("token") != row["token"] or "job_id" not in result:
        raise RunpodError("The Runpod worker returned an invalid submission receipt.")
    return None if result["job_id"] is None else validate_job_id(result["job_id"])


def _shard_reply(db, client, row, storage, cancel_event):
    job_id = row["job_id"]
    if job_id:
        return client.status(job_id)
    job_id = _receipt(client, row, storage=storage, cancel_event=cancel_event)
    if job_id:
        with db:
            db.execute("UPDATE shards SET job_id=?,state='submitted' WHERE token=?", (job_id, row["token"]))
        return client.status(job_id)
    if time.time() - row["submitted"] >= JOB_TTL_SECONDS:
        return {"status": "EXPIRED"}
    # A missing receipt can mean the first worker hasn't started yet.
    # Let the user check the queue before retrying the lookup.
    with db:
        db.execute("UPDATE shards SET state='awaiting' WHERE token=?", (row["token"],))
    return None


def _worker_failed(reply):
    output = reply.get("output")
    return reply.get("status") != "COMPLETED" or (isinstance(output, dict) and "error" in output)


def _shard_replies(db, client, rows, storage, cancel_event):
    if storage is not None:
        # Run independent status calls concurrently. Handle published shards
        # before inspecting failures that may require a queued recovery job.
        with ThreadPoolExecutor(max_workers=_S3_POLL_WORKERS) as pool:
            futures = {pool.submit(client.status, row["job_id"]): row for row in rows if row["job_id"]}
            failures = []
            try:
                for future in as_completed(futures):
                    if _cancelled(cancel_event):
                        return
                    row, reply = futures[future], future.result()
                    if reply.get("status") in _TERMINAL and _worker_failed(reply):
                        failures.append((row, reply))
                    else:
                        yield row, reply
            finally:
                for future in futures:
                    future.cancel()
        yield from failures
        rows = [row for row in rows if not row["job_id"]]
    for row in rows:
        if _cancelled(cancel_event):
            return
        reply = _shard_reply(db, client, row, storage, cancel_event)
        if reply is not None:
            yield row, reply


def _refresh_shards(session, db, plan, client, cancel_event, *, storage=None, on_shard_saved=None):
    # Rotate through the jobs that haven't been polled recently.
    if _cancelled(cancel_event):
        return
    rows = db.execute(
        "SELECT * FROM shards WHERE plan=? AND state IN ('submitted','uncertain','recover') "
        "AND polled<=? ORDER BY polled,rowid LIMIT ?",
        (plan["id"], time.time() - 2, 8 if storage is None else _S3_POLL_BATCH),
    ).fetchall()
    if not rows:
        return
    with ExitStack() as project_stack, closing(_shard_replies(db, client, rows, storage, cancel_event)) as replies:
        project = None
        for row, reply in replies:
            if _cancelled(cancel_event):
                return
            token = row["token"]
            status = reply.get("status")
            if status in _BUSY:
                with db:
                    db.execute("UPDATE shards SET polled=? WHERE token=?", (time.time(), token))
                continue
            if status not in _TERMINAL:
                raise RunpodError("Runpod returned an unrecognized job state.")
            if project is None:
                work = render_directory(session, plan)
                project_stack.enter_context(_render_lock(work))
                project = project_stack.enter_context(_open_render_project(work))
            indices = json.loads(row["lines"])
            saved = collect_shard(
                client, project, token, indices, validated=plan["validate_audio"], cancel_event=cancel_event,
                storage=storage, fallback_if_missing=storage is not None and _worker_failed(reply),
            )
            state = "collected" if len(saved) == len(indices) else "incomplete"
            if state == "incomplete" and row["state"] == "recover":
                state = "pending"
            with db:
                db.execute("UPDATE shards SET state=?, saved=?,polled=0 WHERE token=?", (state, len(saved), token))
            if storage is None:
                return
            if on_shard_saved is not None:
                on_shard_saved()


def _finish(session, db, plan, on_telemetry, cancel_event):
    work = render_directory(session, plan)
    runtime = WebRuntimeSettings(**plan["runtime"])
    with _render_lock(work), _open_render_project(work) as project:
        selected = range(plan["first"] - 1, plan["last"])
        selected_missing = {i for i in selected if not complete_line(project, i, validated=plan["validate_audio"])}
        if selected_missing:
            # A local take disappeared after collection. Recollect using its
            # durable token before considering another inference submission.
            recoverable = set()
            with db:
                for row in db.execute("SELECT token,lines FROM shards WHERE plan=?", (plan["id"],)).fetchall():
                    affected = selected_missing.intersection(json.loads(row["lines"]))
                    if affected:
                        recoverable.update(affected)
                        db.execute("UPDATE shards SET state='submitted', saved=saved-?,polled=0 WHERE token=?",
                                   (len(affected), row["token"]))
            if selected_missing - recoverable:
                phase(db, plan, "stopped")
                raise RunpodError("A reused local take is missing. Start generation again to render the missing lines.")
            return None
        if not plan["auto_concat"]:
            phase(db, plan, "complete")
            return None
        if any(not complete_line(project, i, validated=plan["validate_audio"])
               for i in range(len(project.phrase_groups)) if i not in selected):
            phase(db, plan, _MORE_LINES_NEEDED)
            return None
        output = safe_child(work, "audiobook.abr.m4b")
        if not _automatic_export_matches(output, runtime.aac_bitrate):
            _notify(db, plan, on_telemetry, assembling=True)
            prefs = runtime.generation_prefs(str(work), validate_audio=plan["validate_audio"])
            _export_checkpoint(SimpleNamespace(project=project, prefs=prefs), output, len(project.phrase_groups), cancel_event)
        phase(db, plan, "exported")
        return str(output)


def refresh_runpod_render(session, *, endpoint_id, api_key, on_telemetry=None, cancel_event=None, on_status=None):
    client = RunpodClient(endpoint_id, api_key)
    with manifest(session, write=True) as db, ExitStack() as connections:
        plan = _get_plan(db, client)
        _check_revision(session, plan)
        output = None
        if plan["phase"] == "exported":
            path = safe_child(render_directory(session, plan), "audiobook.abr.m4b")
            if _automatic_export_matches(path, plan["runtime"]["aac_bitrate"]):
                return describe(db, plan), str(path)
            phase(db, plan, "running")
        if plan["phase"] in _FINISHED_WITHOUT_EXPORT:
            return describe(db, plan), None
        if plan["phase"] not in _ACTIVE:
            raise RunpodError(describe(db, plan) + " Resume the saved render to continue.")
        if _cancelled(cancel_event):
            return describe(db, plan), None
        storage = connections.enter_context(_collection_storage(client, api_key)) if plan["sha256"] else None
        if plan["phase"] == "submitting":
            if storage is not None:
                storage.check_access(cancel_event=cancel_event)
            _submit(session, db, plan, client, cancel_event, on_status=on_status)
        latest_update = None

        def report_telemetry(update):
            nonlocal latest_update
            if update != latest_update:
                on_telemetry(update)
                latest_update = update

        telemetry = report_telemetry if on_telemetry else None

        def report_shard_saved():
            _notify(db, plan, telemetry)
            if on_status:
                on_status(describe(db, plan))

        _refresh_shards(session, db, plan, client, cancel_event, storage=storage, on_shard_saved=report_shard_saved)
        if _cancelled(cancel_event):
            return describe(db, plan), None
        states = {row[0] for row in db.execute("SELECT DISTINCT state FROM shards WHERE plan=?", (plan["id"],))}
        if "pending" in states:
            if storage is not None:
                storage.check_access(cancel_event=cancel_event)
            _submit(session, db, plan, client, cancel_event, on_status=on_status)
        elif states <= {"collected", "incomplete", "awaiting"}:
            if "awaiting" in states:
                phase(db, plan, "awaiting receipt")
                raise RunpodError(
                    describe(db, plan) + " Runpod may have accepted the submission. Check the endpoint queue "
                    "and resume after the worker starts. This shard has not been resubmitted."
                )
            if "incomplete" in states:
                phase(db, plan, "incomplete")
                raise RunpodError(describe(db, plan) + " Resume to retry incomplete shards from their saved checkpoints.")
            output = _finish(session, db, plan, telemetry, cancel_event)
        _notify(db, plan, telemetry)
        return describe(db, plan), output


def resume_runpod_render(session, *, endpoint_id, api_key):
    client = RunpodClient(endpoint_id, api_key)
    with manifest(session, write=True) as db:
        plan = _get_plan(db, client)
        _check_revision(session, plan)
        if plan["phase"] in {"stopping", "stopped", "incomplete", "awaiting receipt"}:
            with db:
                db.execute("UPDATE shards SET state='uncertain', polled=0 WHERE plan=? AND state='awaiting'", (plan["id"],))
                db.execute("UPDATE shards SET state='pending', polled=0 WHERE plan=? AND state='incomplete'", (plan["id"],))
                db.execute("UPDATE shards SET state='recover', polled=0 WHERE plan=? AND state='submitted'", (plan["id"],))
            phase(db, plan, "submitting")
        return describe(db, plan)


def _cancel_job(client, job_id):
    try:
        client.cancel(job_id)
    except RunpodError:
        if client.status(job_id).get("status") not in _TERMINAL:
            raise


def cancel_runpod_render(session, *, endpoint_id, api_key):
    client = RunpodClient(endpoint_id, api_key)
    with manifest(session, write=True) as db:
        plan = _get_plan(db, client)
        if plan["phase"] in _FINISHED_WITHOUT_EXPORT | {"exported"}:
            return describe(db, plan)
        phase(db, plan, "stopping")
        uncertain = 0
        failures = 0
        staging = db.execute(
            "SELECT part,job_id FROM staging WHERE plan=? AND acknowledged=0", (plan["id"],),
        ).fetchall()
        shards = db.execute(
            "SELECT * FROM shards WHERE plan=? AND state IN ('submitted','uncertain','recover','awaiting')", (plan["id"],)
        ).fetchall()
        # Cancel known jobs before a receipt lookup can wait for a worker.
        with ThreadPoolExecutor(max_workers=_CANCEL_WORKERS) as pool:
            requests = {pool.submit(_cancel_job, client, row["job_id"]): row["part"] for row in staging}
            requests.update({pool.submit(_cancel_job, client, row["job_id"]): None for row in shards if row["job_id"]})
            for request in as_completed(requests):
                try:
                    request.result()
                except RunpodError:
                    failures += 1
                else:
                    part = requests[request]
                    if part is not None:
                        with db:
                            db.execute("DELETE FROM staging WHERE plan=? AND part=?", (plan["id"], part))
        for row in shards:
            if row["job_id"]:
                continue
            try:
                job_id = _receipt(client, row)
                if job_id:
                    with db:
                        db.execute("UPDATE shards SET job_id=?,state='submitted' WHERE token=?", (job_id, row["token"]))
                    _cancel_job(client, job_id)
                elif time.time() - row["submitted"] < JOB_TTL_SECONDS:
                    uncertain += 1
            except RunpodError:
                failures += 1
        if uncertain or failures:
            raise RunpodError(f"Cancel requested. {uncertain} submissions have no receipt yet and {failures} requests "
                              "could not be confirmed. Check the Runpod queue and retry cancellation.")
        phase(db, plan, "stopped")
        return describe(db, plan) + " Cancellation requested for submitted jobs."
