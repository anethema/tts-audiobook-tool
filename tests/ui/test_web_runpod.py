"""Render coordination against a temporary worker volume and a simulated queue."""
import base64
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from tts_audiobook_tool import runpod_worker, web_runpod, web_runpod_client
from tts_audiobook_tool.app_types import Book, BookSection
from tts_audiobook_tool.app_types.app_metadata import AppMetadata
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.constants import AAC_BITRATE_DEFAULT, AAC_BITRATES
from tts_audiobook_tool.l import L
from tts_audiobook_tool.project_support.sound_segment_util import SoundSegmentUtil
from tts_audiobook_tool.web_backend import BookSession
from tts_audiobook_tool.web_render import RenderVoice
from tts_audiobook_tool.web_runpod_client import RunpodClient, RunpodError
from tts_audiobook_tool.web_runpod_manifest import manifest
from tts_audiobook_tool.web_runtime_settings import WebRuntimeSettings


@pytest.fixture
def queue(tmp_path, monkeypatch):
    L.init("test_runpod")
    volume = tmp_path / "volume"
    volume.mkdir()
    monkeypatch.setenv("RUNPOD_VOLUME_PATH", str(volume))
    directory = tmp_path / "local"
    directory.mkdir()
    book = Book([BookSection([PhraseGroup([Phrase(text, Reason.SENTENCE)])
                              for text in ["This is the first line.", "This is the last line."]], title="A chapter")],
                title="A book")
    session = BookSession(book, str(directory))

    class Queue:
        endpoint_id = "endpoint"
        submissions = []
        calls = []
        lose_reply = False
        missing_index = None
        corrupt = None

        def invoke(self, payload, **_options):
            self.calls.append(payload["action"])
            result = runpod_worker._handle({"input": payload}, threading.Event())
            if payload["action"] == "collect" and self.corrupt:
                self.corrupt(result)
            return result

        def submit(self, payload):
            self.submissions.append(payload)
            job_id = f"job-{len(self.submissions)}"
            token = payload["token"]
            folder = runpod_worker._volume() / "renders" / token
            segments = folder / "segments"
            segments.mkdir(parents=True, exist_ok=True)
            (folder / "receipt.json").write_text(json.dumps(job_id))
            (folder / f"receipt-{payload['attempt']}.json").write_text(json.dumps(job_id))
            (folder / "artifacts.json").unlink(missing_ok=True)
            hashes = {}
            for index in payload["indices"]:
                group = book.phrase_groups[index]
                digest = SoundSegmentUtil.calc_segment_hash(index, group.text)
                hashes[str(index)] = digest
                if index == self.missing_index:
                    continue
                path = segments / f"[{index+1:05d}] [{digest}] [breeze2] [none] test.flac"
                soundfile.write(path, np.sin(np.arange(24000) * 0.07) * 0.2, 24000)
                source = group.spoken_text("en")
                path.with_suffix(".json").write_text(json.dumps({
                    "version": 4, "type": "segment_stt_info", "language_code": "en", "index_1b": index + 1,
                    "source": source, "prompt": source, "transcript": source,
                    "normalized_source": source, "normalized_transcript": source, "timed_phrases": [],
                    "transcript_words": [], "findings": {},
                }))
            (folder / "request.json").write_text(json.dumps({"indices": hashes}))
            if self.lose_reply:
                raise RunpodError("connection interrupted")
            return job_id

        def status(self, job_id):
            return {"status": "EXPIRED"}

        def cancel(self, job_id):
            self.calls.append("cancel")

    fake = Queue()
    monkeypatch.setattr(web_runpod, "RunpodClient", lambda endpoint, key: fake)
    return session, fake


AUTH = {"endpoint_id": "endpoint", "api_key": "private-test-key"}
CAST = {"NARRATOR": RenderVoice(instructions="calm voice")}


def test_expired_run_is_collected_and_assembled_locally(queue, monkeypatch):
    session, fake = queue
    monkeypatch.setattr(runpod_worker, "COLLECT_BATCH_CHUNK_BYTES", 4096)
    bitrate = next(value for value in AAC_BITRATES if value != AAC_BITRATE_DEFAULT)
    runtime = WebRuntimeSettings(aac_bitrate=bitrate)
    saved_status = web_runpod.start_runpod_render(session, CAST, runtime_settings=runtime, **AUTH)
    assert len(fake.submissions) == 1
    inputs, _ = runpod_worker._snapshot(fake.submissions[0], runpod_worker._volume())
    assert inputs["runtime_settings"]["checkpoint_format"] == "aac"
    assert inputs["runtime_settings"]["aac_bitrate"] == bitrate

    with manifest(session, write=True) as db, db:
        row = db.execute("SELECT id,config FROM plans").fetchone()
        config = json.loads(row["config"])
        config["runtime"]["checkpoint_format"] = "flac"
        db.execute("UPDATE plans SET config=? WHERE id=?", (json.dumps(config), row["id"]))
    assert web_runpod.start_runpod_render(session, CAST, runtime_settings=runtime, **AUTH) == saved_status
    assert len(fake.submissions) == 1

    status, output = web_runpod.refresh_runpod_render(session, **AUTH)
    assert "2/2" in status
    assert Path(output).stat().st_size > 1000
    assert AppMetadata.load_from_file(output).title == "A book"
    stamp = json.loads(Path(output).with_suffix(".bitrate.json").read_text(encoding="utf-8"))
    assert stamp["bitrate"] == bitrate
    assert fake.calls.count("collect") > 1
    assert fake.calls.count("stage") == 1
    assert not web_runpod.runpod_render_active(session)
    web_runpod.start_runpod_render(session, CAST, runtime_settings=runtime, **AUTH)
    assert len(fake.submissions) == 1
    assert web_runpod.refresh_runpod_render(session, **AUTH)[1] == output
    assert AUTH["api_key"].encode() not in (Path(session.project_dir) / ".runpod" / "jobs.sqlite3").read_bytes()


def test_uncertain_submission_resolves_by_receipt_without_replay(queue):
    session, fake = queue
    fake.lose_reply = True
    with pytest.raises(RunpodError, match="interrupted"):
        web_runpod.start_runpod_render(session, CAST, auto_concat=False, **AUTH)
    assert web_runpod.runpod_render_active(session)
    status, output = web_runpod.refresh_runpod_render(session, **AUTH)
    assert output is None and "2/2" in status
    assert "lookup" in fake.calls
    assert len(fake.submissions) == 1


@pytest.fixture
def direct_storage(monkeypatch):
    calls = []
    monkeypatch.setattr(web_runpod, "_s3_volumes", OrderedDict())
    monkeypatch.setattr(web_runpod, "load_s3_credentials", lambda endpoint: ("test-user", "test-secret"))

    def discover(endpoint, api_key):
        assert endpoint == AUTH["endpoint_id"] and api_key == AUTH["api_key"]
        calls.append("discover")
        return "EU-RO-1", "storage123"

    class Storage:
        def __init__(self, region, volume, key, secret):
            assert (region, volume, key, secret) == ("EU-RO-1", "storage123", "test-user", "test-secret")

        def __enter__(self):
            return self

        def __exit__(self, *_):
            calls.append("close")

        def check_access(self, *, cancel_event=None):
            calls.append("head")

        def read_manifest(self, token, *, cancel_event=None):
            shard = runpod_worker._volume() / "renders" / token
            request = json.loads((shard / "request.json").read_bytes())
            calls.append("manifest")
            return json.dumps(runpod_worker._artifacts(shard, request)).encode()

        def read_receipt(self, token, attempt, *, cancel_event=None):
            calls.append("receipt")
            directory = runpod_worker._volume() / "renders" / token
            path = directory / f"receipt-{attempt}.json"
            return json.loads(path.read_bytes()) if path.is_file() else None

        def download_artifacts(self, token, entries, folder, *, cancel_event=None):
            segments = runpod_worker._volume() / "renders" / token / "segments"
            calls.append("download")
            for _, name, _, _ in entries:
                (folder / name).write_bytes((segments / name).read_bytes())

    monkeypatch.setattr(web_runpod, "discover_network_volume", discover)
    monkeypatch.setattr(web_runpod, "RunpodS3Storage", Storage)
    return Storage, calls


def test_successful_saved_render_collects_from_s3_without_launching_storage_jobs(queue, direct_storage, monkeypatch):
    session, fake = queue
    _, calls = direct_storage
    monkeypatch.setattr(fake, "status", lambda job_id: {"status": "COMPLETED"})
    web_runpod.start_runpod_render(session, CAST, auto_concat=False, **AUTH)

    status, output = web_runpod.refresh_runpod_render(session, **AUTH)

    assert output is None and "2/2" in status
    assert fake.calls == ["stage"]
    assert calls == ["discover", "head", "close", "manifest", "download", "close"]


def test_s3_recovers_lost_submission_without_a_receipt_worker(queue, direct_storage):
    session, fake = queue
    _, calls = direct_storage
    fake.lose_reply = True
    with pytest.raises(RunpodError, match="interrupted"):
        web_runpod.start_runpod_render(session, CAST, auto_concat=False, **AUTH)

    assert "2/2" in web_runpod.refresh_runpod_render(session, **AUTH)[0]
    assert len(fake.submissions) == 1
    assert fake.calls == ["stage"]
    assert calls.count("receipt") == 1
    with manifest(session) as db:
        assert db.execute("SELECT state,job_id FROM shards").fetchone()[:] == ("collected", "job-1")


def test_invalid_s3_credentials_prevent_worker_submission(queue, direct_storage, monkeypatch):
    session, fake = queue
    storage, _ = direct_storage

    def rejected(*args, **kwargs):
        raise RunpodError("Runpod S3 could not access the volume.")

    monkeypatch.setattr(storage, "check_access", rejected)
    with pytest.raises(RunpodError, match="could not access"):
        web_runpod.start_runpod_render(session, CAST, auto_concat=False, **AUTH)

    assert not fake.calls and not fake.submissions
    assert not web_runpod.runpod_render_status(session)


@pytest.mark.parametrize("status, fallback", [
    ({"status": "COMPLETED"}, False),
    ({"status": "COMPLETED", "output": {"error": "worker failed"}}, True),
    ({"status": "EXPIRED"}, True),
])
def test_missing_s3_manifest_only_launches_recovery_for_unsuccessful_or_expired_shards(
    queue, direct_storage, monkeypatch, status, fallback,
):
    session, fake = queue
    storage, _ = direct_storage
    monkeypatch.setattr(storage, "read_manifest", lambda *args, **kwargs: None)
    monkeypatch.setattr(fake, "status", lambda job_id: status)
    web_runpod.start_runpod_render(session, CAST, auto_concat=False, **AUTH)

    if fallback:
        assert "2/2" in web_runpod.refresh_runpod_render(session, **AUTH)[0]
        assert "collect" in fake.calls
    else:
        with pytest.raises(RunpodError, match="artifact manifest is missing"):
            web_runpod.refresh_runpod_render(session, **AUTH)
        assert "0/2" in web_runpod.runpod_render_status(session)
        assert fake.calls == ["stage"]


def test_s3_refresh_polls_concurrently_and_opens_project_once_for_ready_shards(queue, direct_storage, monkeypatch):
    session, fake = queue
    web_runpod.start_runpod_render(session, CAST, auto_concat=False, **AUTH)
    with web_runpod.manifest(session, write=True) as db:
        plan = web_runpod.latest(db)
        with db:
            db.execute("UPDATE shards SET lines='[0]' WHERE plan=?", (plan["id"],))
            db.executemany(
                "INSERT INTO shards(plan,token,lines,state,job_id) VALUES(?,?,?,'submitted',?)",
                [(plan["id"], "f" * 32, "[1]", "job-2"), (plan["id"], "a" * 32, "[1]", "job-3")],
            )
    check = threading.Barrier(3)

    def job_status(job_id):
        check.wait(timeout=5)
        return {"status": "IN_QUEUE" if job_id == "job-3" else "COMPLETED"}

    opens, imported, updates, statuses = [], [], [], []
    original_open = web_runpod._open_render_project

    @contextmanager
    def open_once(path):
        opens.append(path)
        with original_open(path) as project:
            yield project

    def collect(client, project, token, indices, *, storage, fallback_if_missing, **kwargs):
        assert storage and not fallback_if_missing
        assert len(imported) == len(updates) == len(statuses)
        imported.extend(indices)
        return set(indices)

    monkeypatch.setattr(fake, "status", job_status)
    monkeypatch.setattr(web_runpod, "_open_render_project", open_once)
    monkeypatch.setattr(web_runpod, "collect_shard", collect)
    status, _ = web_runpod.refresh_runpod_render(session, **AUTH, on_telemetry=updates.append, on_status=statuses.append)

    assert sorted(imported) == [0, 1]
    assert len(opens) == 1
    assert [(update.processed, update.total) for update in updates] == [(1, 2), (2, 2)]
    assert "1/2" in statuses[0] and "2/2" in statuses[1]
    assert "1 submitted" in status and "2 collected" in status


@pytest.mark.parametrize("finish", [True, False], ids=["cold-start-succeeds", "queue-timeout"])
def test_runpod_stage_polls_the_original_job_past_five_minutes(queue, monkeypatch, finish):
    session, fake = queue
    client = RunpodClient(**AUTH)
    invoke = fake.invoke
    elapsed = 0
    calls = []
    updates = []

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds

    def request(method, operation, *, body=None, **_options):
        calls.append((method, operation))
        if method == "POST":
            assert operation == "runsync?wait=2000"
            stage_payload.append(body["input"])
            return {"status": "IN_QUEUE", "id": "stage-job"}
        assert operation == "status/stage-job"
        if finish and elapsed >= 1000:
            return {"status": "COMPLETED", "output": invoke(stage_payload[0])}
        return {"status": "IN_QUEUE"}

    stage_payload = []
    monkeypatch.setattr(web_runpod_client, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep))
    monkeypatch.setattr(client, "_request", request)
    monkeypatch.setattr(fake, "invoke", client.invoke)

    if finish:
        assert "running" in web_runpod.start_runpod_render(session, CAST, **AUTH, on_status=updates.append)
        assert elapsed == 1000 and len(fake.submissions) == 1
    else:
        with pytest.raises(RunpodError, match="stage-job.*resuming the saved render"):
            web_runpod.start_runpod_render(session, CAST, **AUTH, on_status=updates.append)
        assert elapsed == 30 * 60 and not fake.submissions

        # A fresh client has no in-memory knowledge of the first POST.
        finish = True
        reconnected = RunpodClient(**AUTH)
        monkeypatch.setattr(reconnected, "_request", request)
        monkeypatch.setattr(fake, "invoke", lambda payload, **options:
                            reconnected.invoke(payload, **options) if payload["action"] == "stage" else invoke(payload))
        web_runpod.resume_runpod_render(session, **AUTH)
        assert "2/2" in web_runpod.refresh_runpod_render(session, **AUTH)[0]
        assert len(fake.submissions) == 1
    assert sum(method == "POST" for method, operation in calls if operation == "runsync?wait=2000") == 1
    assert len(updates) == 1 and "waiting" in updates[0].lower()


def test_stop_cancels_queued_runpod_stage_job(queue, monkeypatch):
    session, fake = queue
    client = RunpodClient(**AUTH)
    stop = threading.Event()
    calls = []

    def request(method, operation, **_options):
        calls.append((method, operation))
        if operation == "runsync?wait=2000":
            stop.set()
            return {"status": "IN_QUEUE", "id": "stage-job"}
        assert operation == "cancel/stage-job"
        return {"status": "CANCELLED"}

    monkeypatch.setattr(client, "_request", request)
    monkeypatch.setattr(fake, "invoke", client.invoke)
    with pytest.raises(RunpodError, match="Stopped preparing"):
        web_runpod.start_runpod_render(session, CAST, **AUTH, cancel_event=stop)
    assert calls == [("POST", "runsync?wait=2000"), ("POST", "cancel/stage-job")]
    assert not fake.submissions
    assert "stopped" in web_runpod.cancel_runpod_render(session, **AUTH)


@pytest.mark.parametrize("terminal", [
    {"status": "EXPIRED"}, {"status": "COMPLETED", "output": {"error": "volume unavailable"}},
], ids=["expired-job", "worker-error"])
def test_failed_staging_part_is_reuploaded_without_resending_completed_parts(queue, monkeypatch, terminal):
    session, fake = queue
    client = RunpodClient(**AUTH)
    invoke = fake.invoke
    uploads = []
    reconnected = False
    monkeypatch.setattr(web_runpod, "_PART_SIZE", 128)

    def request(method, operation, *, body=None, **_options):
        if method == "POST":
            assert operation == "runsync?wait=2000"
            payload = body["input"]
            uploads.append(payload)
            part = payload["part"]
            if part == 1 and not reconnected:
                return {"status": "IN_QUEUE", "id": "lost-stage-job"}
            return {"status": "COMPLETED", "id": f"stage-{part}", "output": invoke(payload)}
        assert operation == "status/lost-stage-job"
        if not reconnected:
            raise RunpodError("connection interrupted")
        return terminal

    monkeypatch.setattr(web_runpod_client, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda seconds: None))
    monkeypatch.setattr(client, "_request", request)
    monkeypatch.setattr(fake, "invoke", lambda payload, **options:
                        client.invoke(payload, **options) if payload["action"] == "stage" else invoke(payload))

    with pytest.raises(RunpodError, match="connection interrupted"):
        web_runpod.start_runpod_render(session, CAST, **AUTH)
    assert [payload["part"] for payload in uploads] == [0, 1]
    assert not fake.submissions

    reconnected = True
    web_runpod.resume_runpod_render(session, **AUTH)
    assert "2/2" in web_runpod.refresh_runpod_render(session, **AUTH)[0]
    assert [payload["part"] for payload in uploads] == [0, 1, *range(1, uploads[0]["parts"])]
    assert uploads[1] == uploads[2]
    assert len(fake.submissions) == 1


def test_mismatched_staging_receipt_cannot_complete_upload(queue, monkeypatch):
    session, fake = queue
    client = RunpodClient(**AUTH)
    invoke = fake.invoke
    calls = []
    matches = False

    def request(method, operation, *, body=None, **_options):
        calls.append((method, operation))
        payload = body["input"]
        output = invoke(payload) if matches else {"snapshot": payload["snapshot"], "part": False}
        return {"status": "COMPLETED", "id": "stage-job", "output": output}

    monkeypatch.setattr(client, "_request", request)
    monkeypatch.setattr(fake, "invoke", lambda payload, **options:
                        client.invoke(payload, **options) if payload["action"] == "stage" else invoke(payload))

    with pytest.raises(RunpodError, match="did not acknowledge"):
        web_runpod.start_runpod_render(session, CAST, **AUTH)
    assert not fake.submissions

    matches = True
    assert "2/2" in web_runpod.refresh_runpod_render(session, **AUTH)[0]
    assert calls == [("POST", "runsync?wait=2000"), ("POST", "runsync?wait=2000")]


def test_cancel_saved_staging_job_after_connection_lost(queue, monkeypatch):
    session, fake = queue
    client = RunpodClient(**AUTH)
    calls = []

    def request(method, operation, **_options):
        calls.append((method, operation))
        if method == "POST":
            return {"status": "IN_QUEUE", "id": "saved-stage-job"}
        raise RunpodError("connection interrupted")

    monkeypatch.setattr(web_runpod_client, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda seconds: None))
    monkeypatch.setattr(client, "_request", request)
    monkeypatch.setattr(fake, "invoke", client.invoke)
    with pytest.raises(RunpodError, match="connection interrupted"):
        web_runpod.start_runpod_render(session, CAST, **AUTH)
    cancelled = []
    monkeypatch.setattr(fake, "cancel", cancelled.append)
    assert "stopped" in web_runpod.cancel_runpod_render(session, **AUTH)
    assert cancelled == ["saved-stage-job"]
    assert calls == [("POST", "runsync?wait=2000"), ("GET", "status/saved-stage-job")]
    assert not fake.submissions


def test_partial_result_requires_explicit_resume_and_reuses_remote_token(queue):
    session, fake = queue
    fake.missing_index = 1
    web_runpod.start_runpod_render(session, CAST, auto_concat=False, **AUTH)
    with pytest.raises(RunpodError, match="1/2"):
        web_runpod.refresh_runpod_render(session, **AUTH)
    assert not web_runpod.runpod_render_active(session)
    assert len(fake.submissions) == 1
    fake.missing_index = None
    web_runpod.resume_runpod_render(session, **AUTH)
    status, output = web_runpod.refresh_runpod_render(session, **AUTH)
    assert output is None and "2/2" in status
    first, retry = fake.submissions
    assert first["token"] == retry["token"] and first["attempt"] != retry["attempt"]
    assert fake.calls.count("stage") == 1


def test_unknown_queued_submission_waits_for_explicit_reconnect(queue, monkeypatch):
    session, fake = queue
    fake.lose_reply = True
    with pytest.raises(RunpodError):
        web_runpod.start_runpod_render(session, CAST, auto_concat=False, **AUTH)
    invoke = fake.invoke

    def no_receipt(payload, **options):
        if payload["action"] == "lookup":
            return {"token": payload["token"], "job_id": None}
        return invoke(payload, **options)

    monkeypatch.setattr(fake, "invoke", no_receipt)
    with pytest.raises(RunpodError, match="awaiting receipt"):
        web_runpod.refresh_runpod_render(session, **AUTH)
    assert not web_runpod.runpod_render_active(session)
    monkeypatch.setattr(fake, "invoke", invoke)
    web_runpod.resume_runpod_render(session, **AUTH)
    assert "2/2" in web_runpod.refresh_runpod_render(session, **AUTH)[0]
    assert len(fake.submissions) == 1


def test_cancel_sends_known_requests_before_worker_receipt_lookup(queue, monkeypatch):
    session, fake = queue
    fake.lose_reply = True
    with pytest.raises(RunpodError, match="interrupted"):
        web_runpod.start_runpod_render(session, CAST, auto_concat=False, **AUTH)
    with manifest(session, write=True) as db, db:
        plan = web_runpod.latest(db)
        db.executemany(
            "INSERT INTO shards(plan,token,lines,state,job_id) VALUES(?,?,?,'submitted',?)",
            [(plan["id"], "a" * 32, "[0]", "job-2"), (plan["id"], "b" * 32, "[1]", "job-3")],
        )

    concurrent = threading.Barrier(2)
    cancelled = []
    invoke = fake.invoke

    def cancel(job_id):
        if job_id in {"job-2", "job-3"}:
            concurrent.wait(timeout=5)
        cancelled.append(job_id)

    def find_receipt(payload, **options):
        assert set(cancelled) == {"job-2", "job-3"}
        return invoke(payload, **options)

    monkeypatch.setattr(fake, "cancel", cancel)
    monkeypatch.setattr(fake, "invoke", find_receipt)
    assert "stopped" in web_runpod.cancel_runpod_render(session, **AUTH)
    assert cancelled[-1] == "job-1"


def test_edited_revision_can_cancel_but_cannot_claim_an_earlier_render(queue):
    session, fake = queue
    web_runpod.start_runpod_render(session, CAST, auto_concat=False, **AUTH)
    edited = replace(session, book=Book([], title="Revised"))
    with pytest.raises(RunpodError, match="revision"):
        web_runpod.resume_runpod_render(edited, **AUTH)
    with pytest.raises(RunpodError, match="revision"):
        web_runpod.refresh_runpod_render(edited, **AUTH)
    assert "stopped" in web_runpod.cancel_runpod_render(edited, **AUTH)
    assert fake.calls.count("cancel") == 1
    web_runpod.resume_runpod_render(session, **AUTH)
    assert "2/2" in web_runpod.refresh_runpod_render(session, **AUTH)[0]
    assert len(fake.submissions) == 1


def test_start_queues_entire_selection_before_returning(queue, monkeypatch):
    session, fake = queue
    book = Book([BookSection([PhraseGroup([Phrase(f"Line {i}.", Reason.SENTENCE)]) for i in range(80)])])
    selected = replace(session, book=book)
    requests = []

    def submit(payload):
        requests.append(payload)
        return f"job-{payload['token']}"

    monkeypatch.setattr(fake, "submit", submit)
    web_runpod.start_runpod_render(selected, CAST, first_line=3, last_line=75, batch_size=1, max_in_flight=2, **AUTH)
    assert sorted(i for request in requests for i in request["indices"]) == list(range(2, 75))
    assert len(requests) == 3
    assert len({request["snapshot"] for request in requests}) == 1
    assert fake.calls.count("stage") == 1


def test_partial_range_reuses_validated_audio_and_defers_export(queue):
    session, fake = queue
    web_runpod.start_runpod_render(session, CAST, first_line=1, last_line=1, **AUTH)
    status, output = web_runpod.refresh_runpod_render(session, **AUTH)
    assert output is None and "1/1" in status
    web_runpod.start_runpod_render(session, CAST, **AUTH)
    assert [job["indices"] for job in fake.submissions] == [[0], [1]]
    assert Path(web_runpod.refresh_runpod_render(session, **AUTH)[1]).is_file()


@pytest.mark.parametrize("damage", ["path", "bytes", "sidecar"])
def test_invalid_artifacts_never_enter_local_checkpoint(queue, damage):
    session, fake = queue
    web_runpod.start_runpod_render(session, CAST, auto_concat=False, **AUTH)

    def corrupt(page):
        if damage == "path":
            page["files"][0]["name"] = "../outside.flac"
        elif damage == "bytes":
            page["files"][0]["sha256"] = "0" * 64
        else:
            raw = base64.b64decode(page["data"])
            first = page["files"][0]["size"]
            second = page["files"][1]["size"]
            edited = raw[first:first+second].replace(b'"index_1b": 1', b'"index_1b": 9')
            page["files"][1]["sha256"] = hashlib.sha256(edited).hexdigest()
            page["data"] = base64.b64encode(raw[:first] + edited + raw[first+second:]).decode()

    fake.corrupt = corrupt
    with pytest.raises(RunpodError):
        web_runpod.refresh_runpod_render(session, **AUTH)
    assert not list((Path(session.project_dir) / "renders").glob("*/segments/*.flac"))
    fake.corrupt = None
    assert "2/2" in web_runpod.refresh_runpod_render(session, **AUTH)[0]
    assert len(fake.submissions) == 1


def test_client_pins_origin_and_redacts_provider_error(monkeypatch):
    import requests
    with pytest.raises(RunpodError):
        RunpodClient("https://a.test", "secret")
    calls = []

    def reply(self, method, url, **kwargs):
        calls.append((url, kwargs))
        response = requests.Response()
        response.status_code = 401
        response._content = b'{"error":"secret, manuscript excerpt"}'
        return response

    monkeypatch.setattr(requests.Session, "request", reply)
    with pytest.raises(RunpodError) as error:
        RunpodClient("endpoint", "secret").health()
    assert "secret" not in str(error.value) and "manuscript" not in str(error.value)
    assert calls[0][0] == "https://api.runpod.ai/v2/endpoint/health"
    assert calls[0][1]["allow_redirects"] is False
