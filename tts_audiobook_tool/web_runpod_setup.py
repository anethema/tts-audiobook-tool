"""Provision a queue endpoint and its regional storage through Runpod's management API."""
from __future__ import annotations

from functools import cached_property
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from filelock import FileLock, Timeout
import requests

from tts_audiobook_tool.app_support.JsonSaveUtil import JsonArtifactType, JsonSaveUtil
from tts_audiobook_tool.constants import APP_USER_SUBDIR
from tts_audiobook_tool.runpod_deployment import matches_legacy_worker_release, matches_worker_release, worker_template
from tts_audiobook_tool.web_runpod_client import RunpodError, validate_endpoint_id


MAX_SETUP_WORKERS = 10
_API = "https://api.runpod.io/v2"
_ENDPOINT = "tts-audiobook-worker"
_VOLUME = "tts-audiobook-storage"
_VOLUME_GB = 50
_GPU = "NVIDIA GeForce RTX 5090"
_CUDA = "12.8"
_REGIONAL_TIERS = {"STANDARD", "HIGH_PERFORMANCE"}
_STOCK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
_BUILD_REGISTRY = "registry.runpod.net/"
_GITHUB_REPOSITORY = "anethema-tts-audiobook-tool"
_GITHUB_WORKER_COMMITS = {"11cf75e1f121f87f1b9a408c50fe92dda3913812"}
_BUILDS_IN_PROGRESS = {"PENDING", "BUILDING", "UPLOADING", "TESTING"}
_DEFINITE_REJECTIONS = {400, 401, 402, 403, 404, 405, 415, 422, 429}
_BAD_RESPONSE = "Runpod returned incomplete setup information. Check the Runpod console and try again."
_STATE_ERROR = "Could not access the local Runpod setup state. Check that the app's settings directory is writable."


class _CreateRejected(RunpodError):
    """Runpod rejected the create request without allocating the resource."""


def _resource_id(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value):
        raise RunpodError(_BAD_RESPONSE)
    return value


def _object(value: object) -> dict:
    if not isinstance(value, dict):
        raise RunpodError(_BAD_RESPONSE)
    return value


def _objects(value: object) -> list[dict]:
    if not isinstance(value, list):
        raise RunpodError(_BAD_RESPONSE)
    return [_object(item) for item in value]


def _checkout_commit() -> str | None:
    """Read HEAD from the app checkout, when the app is running from one."""
    try:
        root = Path(__file__).resolve().parents[1]
        if not (root / ".git").exists():
            return None
        env = {name: value for name, value in os.environ.items() if not name.upper().startswith("GIT_")}
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel", "--verify", "HEAD^{commit}"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
            timeout=2, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        lines = result.stdout.splitlines()
        if len(lines) != 2 or Path(os.fsdecode(lines[0])).resolve() != root:
            return None
        if re.fullmatch(rb"[0-9a-f]{40}", lines[1]):
            return lines[1].decode("ascii")
    except (OSError, RuntimeError, subprocess.SubprocessError):
        pass
    return None


class _Control:
    def __init__(self, session: requests.Session, key: str):
        self.session = session
        self.headers = {"Authorization": f"Bearer {key}"}

    @cached_property
    def checkout_commit(self) -> str | None:
        return _checkout_commit()

    def request(self, method: str, path: str, *, scope: str, body=None, params=None, allow_missing=False):
        try:
            reply = self.session.request(
                method, f"{_API}/{path}", headers=self.headers, json=body, params=params,
                timeout=(10, 30), allow_redirects=False,
            )
        except requests.RequestException:
            raise RunpodError("Runpod setup could not reach the management API. Check your connection.") from None
        status = reply.status_code
        if allow_missing and status == 404:
            return None
        if not 200 <= status < 300:
            if status == 401:
                message = "Runpod rejected the API key. Enter a valid Runpod API key."
            elif status == 403:
                message = f"The Runpod API key needs the {scope} permission for this setup step."
            elif status == 402:
                message = "Runpod declined the setup request. Check your Runpod account balance."
            elif status == 429:
                message = "Runpod rate limited setup. Wait a moment and try again."
            else:
                message = f"Runpod setup returned HTTP {status}. Check the Runpod console for account or capacity issues."
            error = _CreateRejected if method == "POST" and status in _DEFINITE_REJECTIONS else RunpodError
            raise error(message)
        try:
            return _object(reply.json())
        except ValueError:
            raise RunpodError(_BAD_RESPONSE) from None

    def list_resources(self, path: str, field: str, *, scope: str) -> list[dict]:
        results = []
        params = {}
        cursors = set()
        while True:
            page = self.request("GET", path, scope=scope, params=params)
            results.extend(_objects(page.get(field)))
            pagination = _object(page.get("pagination"))
            if pagination.get("hasNextPage") is False:
                return results
            cursor = pagination.get("nextCursor")
            if pagination.get("hasNextPage") is not True or not isinstance(cursor, str) or not cursor or cursor in cursors:
                raise RunpodError(_BAD_RESPONSE)
            cursors.add(cursor)
            params = {"cursor": cursor}


def _setup_root() -> Path:
    return Path.home() / APP_USER_SUBDIR / "runpod-setup"


class _CreateJournal:
    """Hold unconfirmed creates across clicks and app restarts, without storing credentials."""

    def __init__(self, path: Path):
        self.path = path
        try:
            self.entries = json.loads(path.read_bytes())
        except FileNotFoundError:
            self.entries = {}
        except ValueError:
            raise RunpodError(_STATE_ERROR) from None
        if not isinstance(self.entries, dict) or self.entries.keys() - {"serverless", "network-volumes"}:
            raise RunpodError(_STATE_ERROR)
        for entry in self.entries.values():
            if not isinstance(entry, dict) or entry.keys() != {"target", "id"}:
                raise RunpodError(_STATE_ERROR)
            _resource_id(entry["target"])
            if entry["id"] != "":
                _resource_id(entry["id"])

    def save(self):
        error = JsonSaveUtil.save(JsonArtifactType.PREFS, self.path, lambda: self.entries)
        if error:
            raise RunpodError(_STATE_ERROR)

    def visible_resources(self, client: _Control, path: str, field: str, *, scope: str) -> list[dict]:
        resources = client.list_resources(path, field, scope=scope)
        receipt = self.entries.get(path, {}).get("id")
        if receipt:
            if any(item.get("id") == receipt for item in resources):
                self.confirm(path)
            else:
                resource = client.request("GET", f"{path}/{receipt}", scope=scope, allow_missing=True)
                if resource is not None:
                    resources.append(resource)
        return resources

    def confirm(self, path: str):
        if path in self.entries:
            del self.entries[path]
            self.save()

    def create(self, client: _Control, path: str, body: dict, *, scope: str, target: str) -> dict:
        if path in self.entries:
            raise RunpodError(_uncertain_create_message(path, self.entries[path]["target"]))
        # Write the reservation first. A lost reply or process exit must never replay a create.
        self.entries[path] = {"target": target, "id": ""}
        self.save()
        try:
            result = client.request("POST", path, scope=scope, body=body)
            self.entries[path]["id"] = _resource_id(result.get("id"))
            self.save()
            return result
        except _CreateRejected:
            self.confirm(path)
            raise
        except RunpodError:
            raise RunpodError(_uncertain_create_message(path, target)) from None


def _uncertain_create_message(path: str, target: str) -> str:
    if path == "network-volumes":
        return (
            f'Runpod has not confirmed creation. Check Storage for the "{_VOLUME}" volume in {target}, then retry setup. '
            "If Runpod confirms it was never created, create a 50 GB Network Volume with that name and data center."
        )
    return (
        f'Runpod has not confirmed creation. Check Serverless for the "{_ENDPOINT}" endpoint, then retry setup. '
        f"If Runpod confirms it was never created, deploy manually with Network Volume {target} and enter the "
        "endpoint ID in Advanced Runpod settings."
    )


def _gpu_pool(client: _Control) -> tuple[str, list[str]]:
    gpus = _objects(client.request("GET", "catalog/gpus", scope="catalog:read").get("gpus"))
    target = next((gpu for gpu in gpus if gpu.get("id") == _GPU), {})
    pool = target.get("pool")
    if not isinstance(pool, str) or not pool:
        raise RunpodError("Runpod does not list an RTX 5090 Serverless GPU pool for this account.")
    if any(not isinstance(gpu.get("id"), str) for gpu in gpus):
        raise RunpodError(_BAD_RESPONSE)
    excluded = sorted({gpu["id"] for gpu in gpus if gpu.get("pool") == pool and gpu["id"] != _GPU})
    return pool, excluded


def _locations(client: _Control, pool: str) -> dict[str, tuple[int, set[str]]]:
    options = client.request(
        "GET", f"catalog/gpus/{_GPU.replace(' ', '%20')}", scope="catalog:read",
        params={"include": "AVAILABILITY", "product": "SERVERLESS", "count": 1, "minCudaVersion": _CUDA},
    )
    if options.get("id") != _GPU or options.get("pool") != pool:
        raise RunpodError(_BAD_RESPONSE)
    stock = {
        _resource_id(region.get("id")): _STOCK[region["availability"]]
        for region in _objects(options.get("dataCenters", [])) if region.get("availability") in _STOCK
    }
    catalog = client.request("GET", "catalog/datacenters", scope="catalog:read")
    locations = {}
    for region in _objects(catalog.get("dataCenters")):
        region_id = _resource_id(region.get("id"))
        types = region.get("networkVolumeTypes")
        if not isinstance(types, list) or not all(isinstance(tier, str) for tier in types):
            raise RunpodError(_BAD_RESPONSE)
        storage = _REGIONAL_TIERS.intersection(types)
        if stock.get(region_id) and storage:
            locations[region_id] = (stock[region_id], storage)
    if not locations:
        raise RunpodError("Runpod reports no RTX 5090 Serverless capacity with regional network storage. Try setup again later.")
    return locations


def _mounted_volume(endpoint: dict) -> str | None:
    mounts = endpoint.get("mounts")
    if not isinstance(mounts, dict):
        return None
    if mounts.get("global") or mounts.get("external"):
        return None
    network = _network_mounts(endpoint)
    return network[0] if len(network) == 1 else None


def _network_mounts(endpoint: dict) -> list[str]:
    mounts = endpoint.get("mounts")
    if isinstance(mounts, dict):
        return [_resource_id(item.get("volumeId")) for item in _objects(mounts.get("network") or [])]
    return [_resource_id(volume) for volume in endpoint.get("networkVolumes") or []]


def discover_network_volume(endpoint_id: str, api_key: str) -> tuple[str, str]:
    """Return the data center and volume ID of an endpoint's regional mount."""
    endpoint_id = validate_endpoint_id(endpoint_id)
    with requests.Session() as session:
        session.trust_env = False
        control = _Control(session, api_key)
        endpoint = control.request("GET", f"serverless/{endpoint_id}", scope="serverless:read")
        if endpoint.get("id") != endpoint_id or endpoint.get("type") != "QUEUE":
            raise RunpodError("Runpod S3 collection requires the configured queue endpoint.")
        volume_id = _mounted_volume(endpoint)
        if volume_id is None or endpoint.get("networkVolumes", [volume_id]) != [volume_id]:
            raise RunpodError("Runpod S3 collection requires exactly one regional Network Volume on the endpoint.")
        env = endpoint.get("env")
        if isinstance(env, dict) and env.get("RUNPOD_VOLUME_PATH", "/runpod-volume") != "/runpod-volume":
            raise RunpodError("Runpod S3 collection requires the Network Volume mounted at /runpod-volume.")
        volume = control.request("GET", f"network-volumes/{volume_id}", scope="volumes:read")
    if volume.get("id") != volume_id or volume.get("type") not in _REGIONAL_TIERS:
        raise RunpodError("Runpod could not verify the regional Network Volume for S3 collection.")
    region = _resource_id(volume.get("dataCenter"))
    regions = endpoint.get("dataCenterIds")
    if not isinstance(regions, list) or (regions and region not in regions):
        raise RunpodError("The Runpod endpoint and its Network Volume must use the same data center for S3 collection.")
    return region, volume_id


def _github_worker_state(client: _Control, endpoint_id: str, endpoint: dict) -> str | None:
    image = endpoint.get("image")
    if endpoint.get("args") or endpoint.get("entrypoint") or endpoint.get("cmd"):
        return None
    builds = client.list_resources(f"serverless/{endpoint_id}/builds", "builds", scope="serverless:read")
    for build in builds:
        commit = build.get("commitHash")
        if build.get("branch") != "feature/runpod-serverless" or not isinstance(commit, str):
            continue
        if commit not in _GITHUB_WORKER_COMMITS and commit != client.checkout_commit:
            continue
        status = build.get("status")
        if image and build.get("imageName") == image and status == "COMPLETED":
            return "ready"
        if status in _BUILDS_IN_PROGRESS:
            return "building"
    return None


def _select_endpoint(client: _Control, endpoints: list[dict], pool: str, excluded: list[str], endpoint_id: str):
    candidates = []
    conflicts = []
    for endpoint in endpoints:
        image = endpoint.get("image")
        current_worker = matches_worker_release(endpoint)
        github_build = isinstance(image, str) and image.startswith(_BUILD_REGISTRY)
        possible_audiobook_build = github_build and _GITHUB_REPOSITORY in image
        reserved_name = endpoint.get("name") == _ENDPOINT
        repair_worker = reserved_name and not current_worker and matches_legacy_worker_release(endpoint)
        if not (endpoint_id or current_worker or github_build or reserved_name or not image):
            continue
        candidate_id = validate_endpoint_id(endpoint.get("id"))
        github_state = None if current_worker or repair_worker else _github_worker_state(client, candidate_id, endpoint)
        if github_state == "building":
            conflicts.append(f"Runpod is building audiobook endpoint {candidate_id}. Wait for its build to complete, then run setup again.")
            continue
        if not (current_worker or repair_worker or github_state == "ready"):
            if endpoint_id or reserved_name or possible_audiobook_build:
                conflicts.append(
                    "Runpod setup could not verify the audiobook worker on the existing endpoint. "
                    "Check its image and Builds tab in the Runpod console, or connect manually if you recognize the worker."
                )
            continue
        gpu = endpoint.get("gpu")
        exclusions = gpu.get("excludedTypes", []) if isinstance(gpu, dict) else None
        volume_id = _mounted_volume(endpoint)
        workers = endpoint.get("workers")
        if (
            endpoint.get("type") != "QUEUE" or not volume_id or not isinstance(gpu, dict)
            or gpu.get("count") != 1 or gpu.get("pools") != [pool] or not isinstance(exclusions, list)
            or not all(gpu_id in exclusions for gpu_id in excluded) or _GPU in exclusions
            or not isinstance(workers, dict) or type(workers.get("max")) is not int or workers["max"] < 0
        ):
            conflicts.append(
                "The existing audiobook endpoint needs Queue routing, one RTX 5090 per worker, "
                "and one regional Network Volume. Check its settings in the Runpod console."
            )
            continue
        env = endpoint.get("env")
        if isinstance(env, dict) and env.get("RUNPOD_VOLUME_PATH", "/runpod-volume") != "/runpod-volume":
            conflicts.append("The existing audiobook endpoint must use its Network Volume at /runpod-volume.")
            continue
        managed = repair_worker or (
            reserved_name and current_worker and isinstance(env, dict)
            and env.get("AUDIOBOOK_WORKER_RELEASE") == worker_template(_ENDPOINT)["env"]["AUDIOBOOK_WORKER_RELEASE"]
        )
        candidates.append((candidate_id, endpoint, volume_id, managed, repair_worker))
    if len(candidates) > 1:
        raise RunpodError("Runpod has multiple audiobook endpoints. Enter the Endpoint ID you want to use.")
    if not candidates and conflicts:
        raise RunpodError(conflicts[0])
    return candidates[0] if candidates else None


def _select_volume(volumes: list[dict], existing_volume: str) -> dict | None:
    if existing_volume:
        exact_id = next((volume for volume in volumes if volume.get("id") == existing_volume), None)
        if exact_id is not None:
            return exact_id
        matches = [volume for volume in volumes if volume.get("name") == existing_volume]
    else:
        matches = [volume for volume in volumes if volume.get("name") == _VOLUME]
    if len(matches) > 1:
        raise RunpodError("Multiple Runpod volumes have that name. Enter the Network Volume ID you want to use.")
    if existing_volume and not matches:
        raise RunpodError("Runpod could not find that Network Volume. Check its ID or exact name in Storage.")
    return matches[0] if matches else None


def _reuse_endpoint(client: _Control, journal: _CreateJournal, selected, existing_volume: str, max_workers: int):
    endpoint_id, endpoint, volume_id, managed, repair_worker = selected
    volume = client.request("GET", f"network-volumes/{volume_id}", scope="volumes:read", allow_missing=True)
    if not volume or volume.get("id") != volume_id or volume.get("type") not in _REGIONAL_TIERS:
        raise RunpodError("Runpod setup could not verify the endpoint's regional Network Volume.")
    volume_region = _resource_id(volume.get("dataCenter"))
    regions = endpoint.get("dataCenterIds")
    if not isinstance(regions, list) or (regions and volume_region not in regions):
        raise RunpodError("The audiobook endpoint and its Network Volume must use the same Runpod data center.")
    if existing_volume and existing_volume not in (volume_id, volume.get("name")):
        raise RunpodError("That endpoint uses a different Network Volume. Enter its attached volume or clear the volume field.")
    pending = ""
    entry = journal.entries.get("serverless")
    if managed and entry and not entry["id"] and entry["target"] == volume_id:
        journal.confirm("serverless")
    elif entry and entry["id"] != endpoint_id:
        pending = " An earlier endpoint creation remains unconfirmed. Check Serverless for it in the Runpod console."
    volume_entry = journal.entries.get("network-volumes")
    if volume_entry and volume_entry["id"] == volume_id:
        journal.confirm("network-volumes")
    elif volume_entry:
        pending += " An earlier volume creation remains unconfirmed. Check Storage for it in the Runpod console."
    limit = endpoint["workers"]["max"]
    connection = f"Connected to Runpod endpoint {endpoint_id}"
    if repair_worker:
        template = worker_template(_ENDPOINT)
        release = template["env"]["AUDIOBOOK_WORKER_RELEASE"]
        updated = client.request(
            "PATCH", f"serverless/{endpoint_id}", scope="serverless:write",
            body={
                "entrypoint": template["entrypoint"], "cmd": template["cmd"],
                "env": {**endpoint["env"], "AUDIOBOOK_WORKER_RELEASE": release},
            },
        )
        updated_env = updated.get("env")
        if (updated.get("id") != endpoint_id or not matches_worker_release(updated)
                or not isinstance(updated_env, dict) or updated_env.get("AUDIOBOOK_WORKER_RELEASE") != release):
            raise RunpodError("Runpod could not confirm the worker update. Check the endpoint in the Runpod console.")
        connection = f"Repaired the audiobook worker on Runpod endpoint {endpoint_id}"
    elif managed and max_workers > limit:
        updated = client.request(
            "PATCH", f"serverless/{endpoint_id}", scope="serverless:write", body={"workers": {"max": max_workers}},
        )
        if _object(updated.get("workers")).get("max") != max_workers:
            raise RunpodError("Runpod could not confirm the new worker limit. Check the endpoint in the Runpod console.")
        return endpoint_id, f"{connection}. Max workers is now {max_workers}.{pending}"
    if limit == 0:
        return endpoint_id, f"{connection}. Raise Max workers in the Runpod console to run jobs.{pending}"
    return endpoint_id, f"{connection} using its existing volume and Max workers of {limit}.{pending}"


def _provision(client: _Control, journal: _CreateJournal, *, endpoint_id: str, max_workers: int, existing_volume: str):
    if endpoint_id:
        endpoint = client.request("GET", f"serverless/{endpoint_id}", scope="serverless:read", allow_missing=True)
        if endpoint is None:
            raise RunpodError(
                "Runpod could not find that endpoint. Check the Endpoint ID and the API key's access, "
                "or clear the Endpoint ID in Advanced Runpod settings to set up an endpoint for this account."
            )
        if endpoint.get("id") != endpoint_id:
            raise RunpodError(_BAD_RESPONSE)
        endpoints = [endpoint]
    else:
        endpoints = journal.visible_resources(client, "serverless", "endpoints", scope="serverless:read")
    pool, excluded = _gpu_pool(client)
    selected = _select_endpoint(client, endpoints, pool, excluded, endpoint_id)
    if selected:
        return _reuse_endpoint(client, journal, selected, existing_volume, max_workers)
    endpoint_entry = journal.entries.get("serverless")
    if endpoint_entry:
        raise RunpodError(_uncertain_create_message("serverless", endpoint_entry["target"]))

    template = worker_template(_ENDPOINT)
    volumes = journal.visible_resources(client, "network-volumes", "networkVolumes", scope="volumes:read")
    volume = _select_volume(volumes, existing_volume)
    entry = journal.entries.get("network-volumes")
    if entry and (not volume or volume.get("name") != _VOLUME or volume.get("dataCenter") != entry["target"]):
        raise RunpodError(_uncertain_create_message("network-volumes", entry["target"]))
    if entry and not entry["id"]:
        journal.confirm("network-volumes")

    locations = _locations(client, pool)
    if volume:
        region = _resource_id(volume.get("dataCenter"))
        volume_id = _resource_id(volume.get("id"))
        storage_status = f"Reused Network Volume {volume_id}."
        if region not in locations or volume.get("type") not in locations[region][1]:
            raise RunpodError(
                "Runpod reports no compatible RTX 5090 Serverless capacity in that volume's data center. "
                "Try again later or enter another Network Volume."
            )
        if not existing_volume and any(volume_id in _network_mounts(endpoint) for endpoint in endpoints):
            raise RunpodError("The audiobook volume is attached to another endpoint. Enter its ID explicitly to share it.")
    else:
        region = min(locations, key=lambda name: ("STANDARD" not in locations[name][1], -locations[name][0], name))
        tier = "STANDARD" if "STANDARD" in locations[region][1] else "HIGH_PERFORMANCE"
        volume = journal.create(
            client, "network-volumes", {"name": _VOLUME, "dataCenter": region, "size": _VOLUME_GB, "type": tier},
            scope="volumes:write", target=region,
        )
        volume_id = _resource_id(volume.get("id"))
        if (volume.get("name"), volume.get("dataCenter"), volume.get("size"), volume.get("type")) != (
            _VOLUME, region, _VOLUME_GB, tier,
        ):
            raise RunpodError(_uncertain_create_message("network-volumes", region))
        storage_status = f"Created a {_VOLUME_GB} GB Network Volume ({volume_id})."

    gpu = {"pools": [pool], "count": 1, "minCudaVersion": _CUDA}
    if excluded:
        gpu["excludedTypes"] = excluded
    body = {
        **template, "type": "QUEUE", "dataCenterIds": [region], "gpu": gpu,
        "mounts": {"network": [{"volumeId": volume_id}]},
        "workers": {"min": 0, "max": max_workers, "idleTimeout": 5, "initTimeout": 900},
        "scaling": {"type": "QUEUE_DELAY", "queueDelay": 4}, "timeout": 2 * 60 * 60 * 1000,
    }
    try:
        created = journal.create(client, "serverless", body, scope="serverless:write", target=volume_id)
    except RunpodError as error:
        raise RunpodError(
            f"{error} Network Volume {volume_id} remains billable. Setup will reuse it with the same settings."
        ) from None
    endpoint_id = validate_endpoint_id(created.get("id"))
    if _object(created.get("workers")).get("min") != 0 or created["workers"].get("max") != max_workers:
        raise RunpodError(f"Runpod created endpoint {endpoint_id} with unexpected worker settings. Check it in the Runpod console.")
    return endpoint_id, (
        f"Created Runpod endpoint {endpoint_id} in {region} with 0 active workers and Max workers of {max_workers}. "
        f"{storage_status}"
    )


def setup_runpod(api_key: str, *, endpoint_id: str = "", max_workers: int = 1, existing_volume: str = "") -> tuple[str, str]:
    """Find or create the audiobook endpoint. Charged creates are serialized per account on this machine."""
    if not isinstance(api_key, str) or not re.fullmatch(r"[A-Za-z0-9._~+/=-]+", api_key.strip()):
        raise RunpodError("Enter a valid Runpod API key for setup.")
    if type(max_workers) is not int or not 1 <= max_workers <= MAX_SETUP_WORKERS:
        raise RunpodError(f"Enter Max workers between 1 and {MAX_SETUP_WORKERS}.")
    with requests.Session() as session:
        session.trust_env = False
        client = _Control(session, api_key.strip())
        account = client.request("GET", "account", scope="account:read")
        account_id = _resource_id(account.get("id"))
        profile = sha256(account_id.encode("ascii")).hexdigest()
        root = _setup_root()
        try:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            with FileLock(root / f"{profile}.lock", timeout=0, mode=0o600):
                journal = _CreateJournal(root / f"{profile}.json")
                return _provision(
                    client, journal, endpoint_id=validate_endpoint_id(endpoint_id) if endpoint_id else "",
                    max_workers=max_workers, existing_volume=existing_volume.strip(),
                )
        except Timeout:
            raise RunpodError("Runpod setup is already running for this account. Wait for it to finish.") from None
        except OSError:
            raise RunpodError(_STATE_ERROR) from None
