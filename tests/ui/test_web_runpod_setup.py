"""Exercise the Runpod management API contract without contacting Runpod."""
import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from threading import Event
from types import SimpleNamespace
from urllib.parse import unquote
import zlib

import pytest
import requests

from tts_audiobook_tool import runpod_deployment, web_runpod_setup as setup
from tts_audiobook_tool.runpod_deployment import worker_template
from tts_audiobook_tool.web_runpod_client import RunpodError


KEY = "rpa_test_setup"
REGION = "US-TX-3"
SECOND_REGION = "EU-RO-1"
POOL = "BLACKWELL_32"
OTHER_GPU = "NVIDIA RTX PRO 4500 Blackwell"
VOLUME_ID = "storage123"
ENDPOINT_ID = "endpoint123"
CHECKOUT_COMMIT = "a" * 40


def _volume(name="existing-audiobook-volume", region=REGION):
    return {"id": VOLUME_ID, "name": name, "size": 50, "dataCenter": region, "type": "STANDARD"}


def _manual_endpoint():
    return {
        "id": ENDPOINT_ID, "name": "my-audiobook-worker", "type": "QUEUE",
        "image": "registry.runpod.net/anethema-tts-audiobook-tool-feature-runpod-serverless-dockerfile:11cf75e1f",
        "gpu": {"pools": [POOL], "count": 1, "excludedTypes": [OTHER_GPU]},
        "mounts": {"network": [{"volumeId": VOLUME_ID}], "global": [], "external": []},
        "dataCenterIds": [REGION, SECOND_REGION], "workers": {"min": 0, "max": 0},
    }


def _page(field, resources, cursor=None):
    return {field: list(resources), "pagination": {"hasNextPage": cursor is not None, "nextCursor": cursor}}


class FakeResponse:
    def __init__(self, body, status=200):
        self.body = deepcopy(body)
        self.status_code = status

    def json(self):
        return self.body


class FakeRunpod:
    def __init__(self):
        self.endpoints = {}
        self.volumes = {}
        self.builds = []
        self.stock = [
            {"id": SECOND_REGION, "availability": "LOW"},
            {"id": REGION, "availability": "HIGH"},
            {"id": "EU-NO-1", "availability": "HIGH"},
        ]
        self.calls = []
        self.overrides = {}

    @property
    def writes(self):
        return [(method, path, body) for method, path, body, _ in self.calls if method != "GET"]

    def session(self):
        provider = self

        class Session:
            trust_env = True

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def request(self, method, url, *, headers, json, params, timeout, allow_redirects):
                assert not self.trust_env and not allow_redirects
                assert timeout == (10, 30)
                assert headers["Authorization"].startswith("Bearer rpa_test_")
                assert url.startswith("https://api.runpod.io/v2/")
                path = unquote(url.removeprefix("https://api.runpod.io/v2/"))
                provider.calls.append((method, path, deepcopy(json), deepcopy(params)))
                return provider.request(method, path, json, params)

        return Session()

    def request(self, method, path, body, params):
        if (method, path) in self.overrides:
            return self.overrides[method, path](body, params)
        if method == "GET":
            if path == "account":
                return FakeResponse({"id": "user_setup", "email": "private@example.invalid"})
            if path == "serverless":
                return FakeResponse(_page("endpoints", self.endpoints.values()))
            if path == "network-volumes":
                return FakeResponse(_page("networkVolumes", self.volumes.values()))
            if path == "catalog/gpus":
                return FakeResponse({"gpus": [{"id": setup._GPU, "pool": POOL}, {"id": OTHER_GPU, "pool": POOL}]})
            if path == f"catalog/gpus/{setup._GPU}":
                assert params == {"include": "AVAILABILITY", "product": "SERVERLESS", "count": 1, "minCudaVersion": "12.8"}
                return FakeResponse({"id": setup._GPU, "pool": POOL, "dataCenters": self.stock})
            if path == "catalog/datacenters":
                return FakeResponse({"dataCenters": [
                    {"id": REGION, "networkVolumeTypes": ["STANDARD", "HIGH_PERFORMANCE"]},
                    {"id": SECOND_REGION, "networkVolumeTypes": ["STANDARD"]},
                    {"id": "EU-NO-1", "networkVolumeTypes": []},
                ]})
            if path == f"serverless/{ENDPOINT_ID}/builds":
                return FakeResponse(_page("builds", self.builds))
            kind, resource = path.split("/", 1)
            resources = self.endpoints if kind == "serverless" else self.volumes
            return FakeResponse(resources[resource]) if resource in resources else FakeResponse({}, 404)
        if method == "POST" and path == "network-volumes":
            self.volumes[VOLUME_ID] = {**body, "id": VOLUME_ID}
            return FakeResponse(self.volumes[VOLUME_ID], 201)
        if method == "POST" and path == "serverless":
            self.endpoints[ENDPOINT_ID] = {**body, "id": ENDPOINT_ID}
            return FakeResponse(self.endpoints[ENDPOINT_ID], 201)
        if method == "PATCH" and path == f"serverless/{ENDPOINT_ID}":
            endpoint = self.endpoints[ENDPOINT_ID]
            if "workers" in body:
                endpoint["workers"].update(body["workers"])
            else:
                assert body.keys() == {"entrypoint", "cmd", "env"}
                command = {key: body[key] for key in ("entrypoint", "cmd")}
                endpoint.update(command, args=json.dumps(command), env=body["env"])
            return FakeResponse(endpoint)
        raise AssertionError(f"Unexpected Runpod call {method} {path}")


@pytest.fixture
def runpod(monkeypatch, tmp_path):
    provider = FakeRunpod()
    monkeypatch.setattr(setup.requests, "Session", provider.session)
    monkeypatch.setattr(setup, "_setup_root", lambda: tmp_path)
    return provider


def test_discover_network_volume_reads_exact_endpoint_and_volume(runpod):
    runpod.endpoints[ENDPOINT_ID] = {**_manual_endpoint(), "networkVolumes": [VOLUME_ID]}
    runpod.volumes[VOLUME_ID] = _volume()

    assert setup.discover_network_volume(ENDPOINT_ID, KEY) == (REGION, VOLUME_ID)
    assert [(method, path) for method, path, _, _ in runpod.calls] == [
        ("GET", f"serverless/{ENDPOINT_ID}"), ("GET", f"network-volumes/{VOLUME_ID}"),
    ]


@pytest.mark.parametrize("change, error", [
    ({"id": "different"}, "configured queue endpoint"),
    ({"networkVolumes": ["alternate"]}, "exactly one"),
    ({"mounts": {"network": [{"volumeId": VOLUME_ID}, {"volumeId": "alternate"}]}}, "exactly one"),
    ({"dataCenterIds": [SECOND_REGION]}, "same data center"),
    ({"env": {"RUNPOD_VOLUME_PATH": "/another"}}, "mounted at /runpod-volume"),
])
def test_discover_network_volume_rejects_inconsistent_endpoint(runpod, change, error):
    runpod.endpoints[ENDPOINT_ID] = {**_manual_endpoint(), **change}
    runpod.volumes[VOLUME_ID] = _volume()

    with pytest.raises(RunpodError, match=error):
        setup.discover_network_volume(ENDPOINT_ID, KEY)
    assert not runpod.writes


@pytest.fixture
def legacy_endpoint(runpod, monkeypatch):
    template = worker_template(setup._ENDPOINT)
    source = b"# Previous worker bootstrap"
    commit = runpod_deployment._LEGACY_SOURCE_COMMIT
    source_hash = runpod_deployment._LEGACY_SOURCE_HASH
    manifest = b"\0".join((template["image"].encode(), commit.encode(), source_hash.encode(), source))
    release = sha256(manifest).hexdigest()
    monkeypatch.setattr(runpod_deployment, "_LEGACY_NATIVE_RELEASE", release)
    command = {
        "entrypoint": template["entrypoint"],
        "cmd": [base64.b64encode(zlib.compress(source)).decode(), commit, source_hash, release],
    }
    endpoint = {
        **_manual_endpoint(), **template, **command, "args": json.dumps(command),
        "env": {**template["env"], "AUDIOBOOK_WORKER_RELEASE": release, "CUSTOM_CACHE": "/data/cache"},
        "workers": {"min": 0, "max": 2, "idleTimeout": 30, "initTimeout": 1200},
        "disk": 45, "scaling": {"type": "QUEUE_DELAY", "queueDelay": 10},
    }
    runpod.endpoints[ENDPOINT_ID] = endpoint
    runpod.volumes[VOLUME_ID] = _volume()
    return endpoint


def test_setup_creates_and_reuses_scale_to_zero_endpoint(runpod):
    endpoint_id, message = setup.setup_runpod(KEY, max_workers=3)

    assert endpoint_id == ENDPOINT_ID and endpoint_id in message
    assert f"Created a 50 GB Network Volume ({VOLUME_ID})" in message
    assert [(method, path) for method, path, _ in runpod.writes] == [
        ("POST", "network-volumes"), ("POST", "serverless"),
    ]
    volume_body, endpoint_body = [body for _, _, body in runpod.writes]
    assert volume_body == {"name": setup._VOLUME, "size": 50, "dataCenter": REGION, "type": "STANDARD"}
    assert endpoint_body["dataCenterIds"] == [REGION]
    assert endpoint_body["type"] == "QUEUE"
    assert endpoint_body["workers"] == {"min": 0, "max": 3, "idleTimeout": 5, "initTimeout": 900}
    assert endpoint_body["mounts"] == {"network": [{"volumeId": VOLUME_ID}]}
    assert endpoint_body["gpu"] == {"count": 1, "pools": [POOL], "excludedTypes": [OTHER_GPU], "minCudaVersion": "12.8"}
    assert all(endpoint_body[field] == value for field, value in worker_template(setup._ENDPOINT).items())

    assert setup.setup_runpod(KEY)[0] == ENDPOINT_ID
    assert len(runpod.writes) == 2
    # Management responses pack structured command arguments into args.
    endpoint = runpod.endpoints[ENDPOINT_ID]
    endpoint["args"] = json.dumps({field: endpoint.pop(field) for field in ("entrypoint", "cmd")})
    assert setup.setup_runpod(KEY, max_workers=10)[0] == ENDPOINT_ID
    assert runpod.writes[-1] == ("PATCH", f"serverless/{ENDPOINT_ID}", {"workers": {"max": 10}})


@pytest.mark.parametrize("representation", ["args", "arrays", "both"])
def test_setup_repairs_verified_legacy_endpoint_in_place(runpod, legacy_endpoint, representation):
    if representation == "args":
        del legacy_endpoint["entrypoint"], legacy_endpoint["cmd"]
    elif representation == "arrays":
        del legacy_endpoint["args"]
    original = deepcopy(legacy_endpoint)
    volume = deepcopy(runpod.volumes[VOLUME_ID])

    endpoint_id, message = setup.setup_runpod(KEY, max_workers=10)

    assert endpoint_id == ENDPOINT_ID and "Repaired the audiobook worker" in message
    template = worker_template(setup._ENDPOINT)
    expected_env = {**original["env"], "AUDIOBOOK_WORKER_RELEASE": template["env"]["AUDIOBOOK_WORKER_RELEASE"]}
    assert runpod.writes == [("PATCH", f"serverless/{ENDPOINT_ID}", {
        "entrypoint": template["entrypoint"], "cmd": template["cmd"], "env": expected_env,
    })]
    for field in original.keys() - {"entrypoint", "cmd", "args", "env"}:
        assert legacy_endpoint[field] == original[field]
    assert runpod.volumes[VOLUME_ID] == volume

    assert setup.setup_runpod(KEY, endpoint_id=ENDPOINT_ID)[0] == ENDPOINT_ID
    assert len(runpod.writes) == 1


@pytest.mark.parametrize("modified", ["image", "name", "entrypoint", "cmd", "args", "release"])
def test_setup_refuses_to_repair_unverified_legacy_endpoint(runpod, legacy_endpoint, modified):
    if modified == "release":
        legacy_endpoint["env"]["AUDIOBOOK_WORKER_RELEASE"] = "unrecognized"
    elif modified == "cmd":
        legacy_endpoint["cmd"][0] = base64.b64encode(zlib.compress(b"# Different bootstrap")).decode()
        legacy_endpoint["args"] = json.dumps({key: legacy_endpoint[key] for key in ("entrypoint", "cmd")})
    else:
        legacy_endpoint[modified] = "unverified"

    with pytest.raises(RunpodError, match="could not verify the audiobook worker"):
        setup.setup_runpod(KEY, endpoint_id=ENDPOINT_ID)
    assert not runpod.writes


def test_explicit_volume_reuses_lower_stock_location(runpod):
    runpod.volumes[VOLUME_ID] = _volume(region=SECOND_REGION)

    endpoint_id, message = setup.setup_runpod(KEY, existing_volume="existing-audiobook-volume")
    assert endpoint_id == ENDPOINT_ID and f"Reused Network Volume {VOLUME_ID}" in message

    (_, path, body), = runpod.writes
    assert path == "serverless" and body["dataCenterIds"] == [SECOND_REGION]


def test_existing_named_volume_is_not_automatically_attached_when_in_use(runpod):
    runpod.volumes[VOLUME_ID] = _volume(name=setup._VOLUME)
    runpod.endpoints["unrelated"] = {
        "id": "unrelated", "name": "other-work", "image": "other-project/image",
        "mounts": {"network": [{"volumeId": "unrelated-volume"}, {"volumeId": VOLUME_ID}]},
    }

    with pytest.raises(RunpodError, match="attached to another endpoint"):
        setup.setup_runpod(KEY)
    assert not runpod.writes


def test_manually_deployed_matching_endpoint_is_found_on_next_page(runpod):
    endpoint = _manual_endpoint()
    runpod.volumes[VOLUME_ID] = _volume()
    runpod.builds = [{
        "id": "build_one", "status": "COMPLETED", "branch": "feature/runpod-serverless",
        "commitHash": next(iter(setup._GITHUB_WORKER_COMMITS)), "imageName": endpoint["image"],
    }]

    def list_endpoints(body, params):
        if params:
            assert params == {"cursor": "page-two"}
            return FakeResponse(_page("endpoints", [endpoint]))
        other = {"id": "unrelated", "image": "other-project/image"}
        return FakeResponse(_page("endpoints", [other], "page-two"))

    runpod.overrides["GET", "serverless"] = list_endpoints
    endpoint_id, message = setup.setup_runpod(KEY, max_workers=10)

    assert endpoint_id == ENDPOINT_ID and "Runpod console" in message
    assert not runpod.writes
    assert not any(path.startswith("catalog/gpus/") for _, path, _, _ in runpod.calls)


def test_waits_for_known_in_progress_build(runpod):
    runpod.endpoints[ENDPOINT_ID] = {**_manual_endpoint(), "image": None}
    runpod.builds = [{
        "id": "build_one", "status": "BUILDING", "branch": "feature/runpod-serverless",
        "commitHash": next(iter(setup._GITHUB_WORKER_COMMITS)), "imageName": None,
    }]

    with pytest.raises(RunpodError, match=f"building audiobook endpoint {ENDPOINT_ID}"):
        setup.setup_runpod(KEY)
    assert not runpod.writes


def test_explicit_unrelated_endpoint_is_never_edited_or_replaced(runpod):
    runpod.endpoints[ENDPOINT_ID] = {**_manual_endpoint(), "image": "foreign-user/audiobook-worker"}

    with pytest.raises(RunpodError, match="could not verify the audiobook worker"):
        setup.setup_runpod(KEY, endpoint_id=ENDPOINT_ID)
    assert not runpod.writes


def test_explicit_known_github_build_is_verified_independent_of_image_naming(runpod):
    endpoint = {**_manual_endpoint(), "image": "custom-registry.example/worker:11cf75e1f"}
    runpod.endpoints[ENDPOINT_ID] = endpoint
    runpod.volumes[VOLUME_ID] = _volume()
    runpod.builds = [{
        "id": "build_one", "status": "COMPLETED", "branch": "feature/runpod-serverless",
        "commitHash": next(iter(setup._GITHUB_WORKER_COMMITS)), "imageName": endpoint["image"],
    }]

    assert setup.setup_runpod(KEY, endpoint_id=ENDPOINT_ID)[0] == ENDPOINT_ID
    assert not runpod.writes


@pytest.mark.parametrize(("commit", "status", "error"), [
    (CHECKOUT_COMMIT, "COMPLETED", None),
    (CHECKOUT_COMMIT, "BUILDING", "building audiobook endpoint"),
    ("b" * 40, "COMPLETED", "could not verify the audiobook worker"),
])
def test_github_build_requires_known_checkout_commit(runpod, monkeypatch, commit, status, error):
    monkeypatch.setattr(setup, "_checkout_commit", lambda: CHECKOUT_COMMIT)
    endpoint = _manual_endpoint()
    if status == "BUILDING":
        endpoint["image"] = None
    runpod.endpoints[ENDPOINT_ID] = endpoint
    runpod.volumes[VOLUME_ID] = _volume()
    runpod.builds = [{
        "id": "build_one", "status": status, "branch": "feature/runpod-serverless",
        "commitHash": commit, "imageName": endpoint["image"],
    }]

    if error:
        with pytest.raises(RunpodError, match=error):
            setup.setup_runpod(KEY)
    else:
        assert setup.setup_runpod(KEY)[0] == ENDPOINT_ID
    assert not runpod.writes


def test_checkout_commit_scopes_git_to_module_repository(monkeypatch, tmp_path):
    root = tmp_path / "checkout"
    package = root / "tts_audiobook_tool"
    package.mkdir(parents=True)
    (root / ".git").write_text("gitdir: another-checkout")
    monkeypatch.setattr(setup, "__file__", str(package / "web_runpod_setup.py"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path / "unrelated"))

    def run(args, **kwargs):
        assert args == ["git", "-C", str(root), "rev-parse", "--show-toplevel", "--verify", "HEAD^{commit}"]
        assert kwargs["timeout"] == 2 and kwargs["check"]
        assert "GIT_WORK_TREE" not in kwargs["env"]
        return SimpleNamespace(stdout=f"{root}\n{CHECKOUT_COMMIT}\n".encode())

    monkeypatch.setattr(setup.subprocess, "run", run)
    assert setup._checkout_commit() == CHECKOUT_COMMIT

    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout=f"{tmp_path}\n{CHECKOUT_COMMIT}\n".encode(),
    ))
    assert setup._checkout_commit() is None


@pytest.mark.parametrize("path", ["network-volumes", "serverless"])
def test_ambiguous_create_is_not_replayed_and_recovers_when_visible(runpod, path, tmp_path):
    def lose_response(body, params):
        raise requests.ReadTimeout(f"private transport data {KEY}")

    runpod.overrides["POST", path] = lose_response
    with pytest.raises(RunpodError, match="has not confirmed creation") as first:
        setup.setup_runpod(KEY)
    with pytest.raises(RunpodError, match="has not confirmed creation"):
        setup.setup_runpod("rpa_test_rotated_key")
    assert KEY not in str(first.value)
    if path == "network-volumes":
        assert REGION in str(first.value) and "create a 50 GB Network Volume" in str(first.value)
    else:
        assert "deploy manually" in str(first.value)
    assert sum(method == "POST" and route == path for method, route, _ in runpod.writes) == 1
    assert all(KEY not in item.read_text() for item in tmp_path.glob("*.json"))

    body = next(body for method, route, body in runpod.writes if method == "POST" and route == path)
    if path == "network-volumes":
        runpod.volumes[VOLUME_ID] = {**body, "id": VOLUME_ID}
    else:
        runpod.endpoints[ENDPOINT_ID] = {**body, "id": ENDPOINT_ID}
    assert setup.setup_runpod(KEY)[0] == ENDPOINT_ID
    assert sum(method == "POST" and route == path for method, route, _ in runpod.writes) == 1


def test_definite_endpoint_rejection_retries_with_same_volume(runpod):
    runpod.overrides["POST", "serverless"] = lambda body, params: FakeResponse({"detail": KEY}, 403)
    with pytest.raises(RunpodError, match=f"serverless:write.*{VOLUME_ID} remains billable") as rejection:
        setup.setup_runpod(KEY)
    assert KEY not in str(rejection.value)
    del runpod.overrides["POST", "serverless"]

    assert setup.setup_runpod(KEY)[0] == ENDPOINT_ID
    assert [path for _, path, _ in runpod.writes] == ["network-volumes", "serverless", "serverless"]


def test_invisible_endpoint_uses_create_receipt_instead_of_recreating(runpod):
    runpod.overrides["GET", "serverless"] = lambda body, params: FakeResponse(_page("endpoints", []))

    assert setup.setup_runpod(KEY)[0] == ENDPOINT_ID
    assert setup.setup_runpod(KEY)[0] == ENDPOINT_ID
    assert [path for _, path, _ in runpod.writes] == ["network-volumes", "serverless"]


def test_no_stock_with_regional_storage_prevents_a_create(runpod):
    runpod.stock = [{"id": "EU-NO-1", "availability": "HIGH"}]

    with pytest.raises(RunpodError, match="no RTX 5090 Serverless capacity with regional network storage"):
        setup.setup_runpod(KEY)
    assert not runpod.writes


def test_concurrent_setup_calls_for_one_account_create_only_once(runpod):
    started = Event()
    release = Event()

    def delayed_create(body, params):
        started.set()
        assert release.wait(5)
        runpod.volumes[VOLUME_ID] = {**body, "id": VOLUME_ID}
        return FakeResponse(runpod.volumes[VOLUME_ID], 201)

    runpod.overrides["POST", "network-volumes"] = delayed_create
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(setup.setup_runpod, KEY)
        try:
            assert started.wait(5)
            with pytest.raises(RunpodError, match="already running"):
                setup.setup_runpod("rpa_test_second_key")
        finally:
            release.set()
        assert first.result(timeout=5)[0] == ENDPOINT_ID
    assert [path for _, path, _ in runpod.writes] == ["network-volumes", "serverless"]
