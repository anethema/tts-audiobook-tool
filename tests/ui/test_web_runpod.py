"""Render coordination against a temporary worker volume and a simulated queue."""
import base64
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
from tts_audiobook_tool.l import L
from tts_audiobook_tool.project_support.sound_segment_util import SoundSegmentUtil
from tts_audiobook_tool.web_backend import BookSession
from tts_audiobook_tool.web_render import RenderVoice
from tts_audiobook_tool.web_runpod_client import RunpodClient, RunpodError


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
    web_runpod.start_runpod_render(session, CAST, **AUTH)
    assert len(fake.submissions) == 1
    status, output = web_runpod.refresh_runpod_render(session, **AUTH)
    assert "2/2" in status
    assert Path(output).stat().st_size > 1000
    assert AppMetadata.load_from_file(output).title == "A book"
    assert fake.calls.count("collect") > 1
    assert fake.calls.count("stage") == 1
    assert not web_runpod.runpod_render_active(session)
    web_runpod.start_runpod_render(session, CAST, **AUTH)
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

    def no_receipt(payload):
        if payload["action"] == "lookup":
            return {"token": payload["token"], "job_id": None}
        return invoke(payload)

    monkeypatch.setattr(fake, "invoke", no_receipt)
    with pytest.raises(RunpodError, match="awaiting receipt"):
        web_runpod.refresh_runpod_render(session, **AUTH)
    assert not web_runpod.runpod_render_active(session)
    monkeypatch.setattr(fake, "invoke", invoke)
    web_runpod.resume_runpod_render(session, **AUTH)
    assert "2/2" in web_runpod.refresh_runpod_render(session, **AUTH)[0]
    assert len(fake.submissions) == 1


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
