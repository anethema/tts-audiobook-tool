"""Direct volume imports of artifacts produced by the deployed worker protocol."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from tts_audiobook_tool import runpod_worker, web_runpod_s3
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.project_support.sound_segment_util import SoundSegmentUtil, get_segment_stt_info_path
from tts_audiobook_tool.web_runpod_client import RunpodError
from tts_audiobook_tool.web_runpod_collect import collect_shard


TOKEN = "a" * 32
BUCKET = "test-network-volume"
PREFIX = f"audiobook-render-v1/renders/{TOKEN}"


@pytest.fixture
def render(tmp_path, monkeypatch):
    pytest.importorskip("boto3")
    from botocore.exceptions import ClientError

    directory = tmp_path / PREFIX
    remote = directory / "segments"
    remote.mkdir(parents=True)
    local = tmp_path / "book" / "segments"
    local.mkdir(parents=True)
    groups = [PhraseGroup([Phrase(text, Reason.SENTENCE)]) for text in ("Line one.", "Line two.")]

    published = []

    def record_segment(audio, *, prune):
        assert not prune and audio.is_file() and get_segment_stt_info_path(audio).is_file()
        published.append(audio)

    project = SimpleNamespace(
        dir_path=local.parent, sound_segments_path=local, language_code="en", phrase_groups=groups,
        get_tts_model_type=lambda: SimpleNamespace(value=SimpleNamespace(file_tag="breeze2")),
        sound_segments=SimpleNamespace(record_published_segment=record_segment),
    )
    hashes = {}
    spoken_text = {}
    for index, group in enumerate(groups):
        digest = SoundSegmentUtil.calc_segment_hash(index, group.text)
        hashes[str(index)] = digest
        audio = remote / f"[{index+1:05d}] [{digest}] [breeze2] [none] café #1.flac"
        soundfile.write(audio, np.sin(np.arange(2400) * 0.07) * 0.2, 24000)
        source = spoken_text[str(index)] = group.spoken_text("en")
        audio.with_suffix(".json").write_text(json.dumps({
            "version": 4, "type": "segment_stt_info", "language_code": "en", "index_1b": index + 1,
            "source": source, "prompt": source, "transcript": source,
            "normalized_source": source, "normalized_transcript": source, "timed_phrases": [],
            "transcript_words": [], "findings": {},
        }), encoding="utf-8")
    request = {"indices": hashes, "timing_language": "en", "spoken_text": spoken_text}
    (directory / "request.json").write_text(json.dumps(request), encoding="utf-8")
    manifest = runpod_worker._artifacts(directory, request)
    gets = []

    def get_object(*, Bucket, Key):
        assert Bucket == BUCKET
        assert Key.startswith(f"{PREFIX}/")
        gets.append(Key)
        try:
            data = (tmp_path / Key).read_bytes()
        except FileNotFoundError:
            raise ClientError({"Error": {"Code": "NoSuchKey"},
                               "ResponseMetadata": {"HTTPStatusCode": 404}}, "GetObject") from None
        return {"Body": BytesIO(data), "ContentLength": len(data)}

    worker_calls = []

    def invoke(payload, *, cancel_event=None):
        worker_calls.append(payload)
        return runpod_worker._handle({"input": payload}, cancel_event or Event())

    monkeypatch.setenv("RUNPOD_VOLUME_PATH", str(tmp_path))
    with web_runpod_s3.RunpodS3Storage("us-il-1", BUCKET, "known-access", "known-secret") as storage:
        monkeypatch.setattr(storage._client, "get_object", get_object)
        yield SimpleNamespace(storage=storage, project=project, local=local, published=published, gets=gets,
                              manifest_path=directory / "artifacts.json", manifest=manifest, remote=remote,
                              worker_calls=worker_calls, worker=SimpleNamespace(invoke=invoke))


def test_downloads_worker_artifact_pairs_and_publishes_native_takes(render, monkeypatch):
    checked = []
    monkeypatch.setattr(render.storage._client, "head_bucket", lambda **kwargs: checked.append(kwargs))
    render.storage.check_access()
    assert checked == [{"Bucket": BUCKET}]
    assert render.storage._client.meta.endpoint_url == "https://s3api-us-il-1.runpod.io"
    config = render.storage._client.meta.config
    assert config.signature_version == "s3v4" and config.s3["addressing_style"] == "path"

    monkeypatch.setattr(web_runpod_s3, "_DOWNLOAD_WORKERS", 2)
    concurrent = Barrier(2)
    get_object = render.storage._client.get_object

    def observe_parallel_gets(**kwargs):
        if "/segments/" in kwargs["Key"]:
            concurrent.wait(timeout=5)
        return get_object(**kwargs)

    monkeypatch.setattr(render.storage._client, "get_object", observe_parallel_gets)
    assert collect_shard(render.worker, render.project, TOKEN, [0, 1], validated=True, storage=render.storage) == {0, 1}
    assert render.worker_calls == []
    assert render.gets[0] == f"{PREFIX}/artifacts.json"
    assert set(render.gets[1:]) == {f"{PREFIX}/segments/{entry.name}" for entry in render.remote.iterdir()}
    assert len(render.published) == 2 and all(f"[take {TOKEN[:12]}]" in path.name for path in render.published)


def test_sends_a_signed_get_to_the_runpod_volume(monkeypatch, tmp_path):
    pytest.importorskip("boto3")
    from botocore.awsrequest import AWSResponse

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "unrelated-aws-access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "unrelated-aws-secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "unrelated-aws-token")
    audio = b"sample"
    calls = []

    def send(request):
        calls.append(request.url)
        assert request.method == "GET"
        assert b"Credential=runpod-access/" in request.headers["Authorization"]
        assert not request.headers.get("X-Amz-Security-Token")
        return AWSResponse(request.url, 200, {"content-length": str(len(audio))}, BytesIO(audio))

    with web_runpod_s3.RunpodS3Storage("US-IL-1", BUCKET, "runpod-access", "runpod-secret") as storage:
        monkeypatch.setattr(storage._client._endpoint.http_session, "send", send)
        name = "café #1.flac"
        entries = [(0, name, len(audio), hashlib.sha256(audio).hexdigest())]
        storage.download_artifacts(TOKEN, entries, tmp_path)
        assert (tmp_path / name).read_bytes() == audio
        assert calls == [f"https://s3api-us-il-1.runpod.io/{BUCKET}/{PREFIX}/segments/caf%C3%A9%20%231.flac"]


def test_bounds_manifest_body_when_content_length_is_missing(render, monkeypatch):
    monkeypatch.setattr(web_runpod_s3, "_MAX_MANIFEST_BYTES", 10)
    body = BytesIO(b"1" * 1024)
    monkeypatch.setattr(render.storage._client, "get_object", lambda **_: {"Body": body})
    with pytest.raises(RunpodError, match="invalid artifact size"):
        render.storage.read_manifest(TOKEN)
    assert body.closed


def test_reads_only_the_requested_attempt_receipt(render):
    attempt = "b" * 32
    path = render.manifest_path.with_name(f"receipt-{attempt}.json")
    path.with_name("receipt.json").write_text('"legacy-job"', encoding="utf-8")
    assert render.storage.read_receipt(TOKEN, None) == "legacy-job"
    assert render.storage.read_receipt(TOKEN, attempt) is None
    path.write_text('"render-job-1"', encoding="utf-8")
    assert render.storage.read_receipt(TOKEN, attempt) == "render-job-1"
    path.write_text('"../../unrelated"', encoding="utf-8")
    with pytest.raises(RunpodError, match="invalid submission receipt"):
        render.storage.read_receipt(TOKEN, attempt)
    with pytest.raises(RunpodError, match="invalid"):
        render.storage.read_receipt(TOKEN, "../receipt.json")
    assert render.gets == [f"{PREFIX}/receipt.json"] + [f"{PREFIX}/receipt-{attempt}.json"] * 3


@pytest.mark.parametrize("bad_data", ["unsafe-file-name", "wrong-checksum", "wrong-timing"])
def test_rejects_bad_artifacts_before_publishing_any_take(render, bad_data):
    if bad_data == "unsafe-file-name":
        render.manifest["1"][0]["name"] = "../artifacts.json"
    elif bad_data == "wrong-checksum":
        render.manifest["1"][0]["sha256"] = "0" * 64
    else:
        timing = render.manifest["1"][1]
        path = render.remote / timing["name"]
        sidecar = json.loads(path.read_bytes())
        sidecar["source"] = "A different line."
        data = json.dumps(sidecar).encode("utf-8")
        path.write_bytes(data)
        timing.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    render.manifest_path.write_text(json.dumps(render.manifest), encoding="utf-8")
    export = render.local.parent / "audiobook.abr.m4b"
    export.touch()
    with pytest.raises(RunpodError, match="artifacts|checksum"):
        collect_shard(render.worker, render.project, TOKEN, [0, 1], validated=True, storage=render.storage,
                      fallback_if_missing=True)
    assert export.is_file() and not list(render.local.iterdir()) and render.worker_calls == []
    if bad_data == "unsafe-file-name":
        assert render.gets == [f"{PREFIX}/artifacts.json"]


def test_worker_fallback_requires_permission_and_a_missing_manifest(render):
    render.manifest_path.unlink()
    with pytest.raises(RunpodError, match="manifest is missing"):
        collect_shard(render.worker, render.project, TOKEN, [0, 1], validated=True, storage=render.storage)
    assert render.worker_calls == []

    # The old worker discovers complete lines from request.json when a render ends before sealing artifacts.json.
    for entry in render.manifest["1"]:
        (render.remote / entry["name"]).unlink()
    assert collect_shard(render.worker, render.project, TOKEN, [0, 1], validated=True, storage=render.storage,
                         fallback_if_missing=True) == {0}
    assert render.worker_calls[0]["action"] == "collect"
    assert len(render.published) == 1


def test_retries_a_truncated_response_and_stops_after_cancel(render, monkeypatch):
    get_object = render.storage._client.get_object
    manifest_gets = 0
    stopped = Event()

    class CancelAfterRead(BytesIO):
        def read(self, size):
            data = super().read(size)
            stopped.set()
            return data

    def interrupted_get(**kwargs):
        nonlocal manifest_gets
        reply = get_object(**kwargs)
        with reply["Body"] as original:
            if kwargs["Key"].endswith("artifacts.json"):
                manifest_gets += 1
                data = original.read(4) if manifest_gets == 1 else original.read()
                reply["Body"] = BytesIO(data)
            else:
                reply["Body"] = CancelAfterRead(original.read())
        return reply

    monkeypatch.setattr(render.storage._client, "get_object", interrupted_get)
    with pytest.raises(RunpodError, match="collection stopped"):
        collect_shard(render.worker, render.project, TOKEN, [0, 1], validated=True, storage=render.storage,
                      cancel_event=stopped)
    assert manifest_gets == 2
    assert not list(render.local.iterdir()) and render.worker_calls == []
    assert not list(Path(render.project.dir_path).glob(".runpod-collect-*"))
