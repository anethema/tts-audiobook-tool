"""Queue a cast Breeze render on Runpod and assemble its native checkpoints locally."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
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
from tts_audiobook_tool.web_book_outputs import _open_render_project
from tts_audiobook_tool.web_analysis_recovery import book_key
from tts_audiobook_tool.web_render import (
    _automatic_export_matches, _cast_book, _cast_voice_labels, _checkpoint_id, _export_checkpoint,
    _project_state, _validated_model_options,
)
from tts_audiobook_tool.web_runpod_client import (
    JOB_TTL_SECONDS, MAX_PARALLEL_SUBMISSIONS, RunpodClient, RunpodError, SubmissionRejected, check_runpod_connection,
)
from tts_audiobook_tool.web_runpod_collect import collect_shard, complete_line
from tts_audiobook_tool.web_runpod_manifest import (
    describe, latest, manifest, phase, progress, render_directory, root, safe_child,
)
from tts_audiobook_tool.web_runtime_settings import WebRuntimeSettings


_PART_SIZE = 2 * 1024**2
_ACTIVE = {"submitting", "running"}
_MORE_LINES_NEEDED = "range complete. More lines need audio for export"
_FINISHED_WITHOUT_EXPORT = {"complete", _MORE_LINES_NEEDED}
_TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT", "EXPIRED"}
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
            if previous["phase"] in _ACTIVE and all(config[k] == previous[k] for k in config):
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
            settings = {"language_code": language, "validate_audio": validate_audio, "batch_size": batch_size,
                        "model_options": options, "word_substitutions": session.word_substitutions,
                        "strictness": strictness, "max_retries": max_retries, "runtime_settings": asdict(runtime)}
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


def _receipt(client, row):
    result = client.invoke({"version": 1, "action": "lookup", "token": row["token"], "attempt": row["attempt"]})
    if result.get("token") != row["token"] or "job_id" not in result:
        raise RunpodError("The Runpod worker returned an invalid submission receipt.")
    return result["job_id"]


def _refresh_shards(session, db, plan, client, cancel_event):
    # Rotate through queued jobs. Limit polling work per browser update and
    # import only one shard at a time so each set of takes is committed promptly.
    rows = db.execute(
        "SELECT * FROM shards WHERE plan=? AND state IN ('submitted','uncertain','recover') "
        "AND polled<=? ORDER BY polled,rowid LIMIT 8", (plan["id"], time.time() - 2),
    ).fetchall()
    for row in rows:
        if _cancelled(cancel_event):
            return
        token = row["token"]
        job_id = row["job_id"]
        if not job_id:
            job_id = _receipt(client, row)
            if job_id:
                with db:
                    db.execute("UPDATE shards SET job_id=?,state='submitted' WHERE token=?", (job_id, token))
            elif time.time() - row["submitted"] < JOB_TTL_SECONDS:
                # Lookup itself runs on a paid worker. Once the first lookup
                # misses, leave further lookups to an explicit reconnect.
                with db:
                    db.execute("UPDATE shards SET state='awaiting' WHERE token=?", (token,))
                continue
        reply = client.status(job_id) if job_id else {"status": "EXPIRED"}
        status = reply.get("status")
        if status in {"IN_QUEUE", "IN_PROGRESS"}:
            with db:
                db.execute("UPDATE shards SET polled=? WHERE token=?", (time.time(), token))
            continue
        if status not in _TERMINAL:
            raise RunpodError("Runpod returned an unrecognized job state.")
        indices = json.loads(row["lines"])
        work = render_directory(session, plan)
        with _render_lock(work), _open_render_project(work) as project:
            saved = collect_shard(client, project, token, indices, validated=plan["validate_audio"],
                                  cancel_event=cancel_event)
        state = "collected" if len(saved) == len(indices) else "incomplete"
        if state == "incomplete" and row["state"] == "recover":
            state = "pending"
        with db:
            db.execute("UPDATE shards SET state=?, saved=?,polled=0 WHERE token=?", (state, len(saved), token))
        return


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
    with manifest(session, write=True) as db:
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
        if plan["phase"] == "submitting":
            _submit(session, db, plan, client, cancel_event, on_status=on_status)
        _refresh_shards(session, db, plan, client, cancel_event)
        if _cancelled(cancel_event):
            return describe(db, plan), None
        states = {row[0] for row in db.execute("SELECT DISTINCT state FROM shards WHERE plan=?", (plan["id"],))}
        if "pending" in states:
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
            output = _finish(session, db, plan, on_telemetry, cancel_event)
        _notify(db, plan, on_telemetry)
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
        for row in db.execute(
            "SELECT part,job_id FROM staging WHERE plan=? AND acknowledged=0", (plan["id"],),
        ).fetchall():
            try:
                _cancel_job(client, row["job_id"])
                with db:
                    db.execute("DELETE FROM staging WHERE plan=? AND part=?", (plan["id"], row["part"]))
            except RunpodError:
                failures += 1
        for row in db.execute(
            "SELECT * FROM shards WHERE plan=? AND state IN ('submitted','uncertain','recover','awaiting')", (plan["id"],)
        ).fetchall():
            try:
                job_id = row["job_id"] or _receipt(client, row)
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
