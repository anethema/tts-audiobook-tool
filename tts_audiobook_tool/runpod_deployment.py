"""Container configuration for app-managed Runpod Serverless workers."""
from __future__ import annotations

import base64
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from typing import Any
import zlib


# Runpod's Ubuntu 24.04 / Python 3.12 / PyTorch 2.8.0 / CUDA 12.8 amd64 image.
_IMAGE = "runpod/pytorch@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851"
_SOURCE_COMMIT = "8ec29136ff80e49df2016911de1563307d62634d"
_SOURCE_HASH = "9e9d70bafbde19a26e0084954d6109d8be7066a5a2b181e0a129ac2d77771739"
_ENTRYPOINT = (
    "/usr/bin/python3.12", "-I", "-u", "-c",
    "import base64,sys,zlib;exec(zlib.decompress(base64.b64decode(sys.argv.pop(1))))",
)
# These three bootstraps shared one source snapshot. Keep their source pin
# independent of the current release so existing endpoints can be upgraded.
_LEGACY_SOURCE_COMMIT = "11cf75e1f121f87f1b9a408c50fe92dda3913812"
_LEGACY_SOURCE_HASH = "fcf5a08ea3183418a84eb5a520b314dd32f222fce348758ecb6e871cbd823ad0"
_LEGACY_NATIVE_RELEASE = "a9f883a9de726fcb9287ee4c115bf67ad867aea370e5516f02f97cf14f0018c6"
_LEGACY_SHARED_INSTALL_RELEASE = "9e4b4c30589a56da6f35ab27b1449462c31d1f381880edd31fe2ef7fc080014e"
_LEGACY_LOCAL_RUNTIME_RELEASE = "c890412a056374383523f39c31897080a2374d90ecadd2a4732268016c3dcfb6"
_LEGACY_AAC_SOURCE_COMMIT = "9ad84b128135e5a664c6b809a87bc3ac7daf0d4d"
_LEGACY_AAC_SOURCE_HASH = "1a6accd3a2b884ff034fccd80def8e59ce822f9ac7a001af7595c24674f3cda0"
_LEGACY_AAC_RELEASE = "dfdc591901748ad3012d1327955798b72af0a70b3ec840b9497a3ba57fcc0ff7"
_MAX_LEGACY_BOOTSTRAP_BYTES = 16384


@cache
def _worker_command() -> tuple[str, ...]:
    source = Path(__file__).with_name("runpod_bootstrap.py").read_text(encoding="utf-8").encode()
    release = sha256(b"\0".join((_IMAGE.encode(), _SOURCE_COMMIT.encode(), _SOURCE_HASH.encode(), source)))
    return base64.b64encode(zlib.compress(source)).decode(), _SOURCE_COMMIT, _SOURCE_HASH, release.hexdigest()


def worker_template(name: str) -> dict[str, Any]:
    """Return container fields for the Runpod v2 Serverless endpoint request."""
    command = _worker_command()
    return {
        "name": name,
        "image": _IMAGE,
        "entrypoint": list(_ENTRYPOINT),
        "cmd": list(command),
        "disk": 20,
        "env": {
            "AUDIOBOOK_WORKER_RELEASE": command[-1],
            "HF_HOME": "/runpod-volume/audiobook-huggingface",
            "HF_HUB_CACHE": "/runpod-volume/audiobook-model-cache",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "HF_XET_HIGH_PERFORMANCE": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    }


def _endpoint_command(endpoint: dict[str, Any]) -> tuple[list[str], list[str]] | None:
    command = {key: endpoint[key] for key in ("entrypoint", "cmd") if key in endpoint}
    if "args" in endpoint:
        try:
            stored = json.loads(endpoint["args"])
        except (TypeError, ValueError, RecursionError):
            return None
        if not isinstance(stored, dict) or any(stored.get(key) != value for key, value in command.items()):
            return None
        command = stored
    entrypoint, cmd = command.get("entrypoint"), command.get("cmd")
    if isinstance(entrypoint, list) and isinstance(cmd, list):
        return entrypoint, cmd
    return None


def matches_worker_release(endpoint: dict[str, Any]) -> bool:
    """Determine whether the endpoint runs the currently supported worker release."""
    return (endpoint.get("image") == _IMAGE
            and _endpoint_command(endpoint) == (list(_ENTRYPOINT), list(_worker_command())))


def matches_legacy_worker_release(endpoint: dict[str, Any]) -> bool:
    """Identify a previously supported worker by its image, command and release fingerprint."""
    image = endpoint.get("image")
    env = endpoint.get("env")
    if image != _IMAGE or not isinstance(env, dict):
        return False
    if not all(isinstance(key, str) and isinstance(value, str) for key, value in env.items()):
        return False
    command = _endpoint_command(endpoint)
    if command is None:
        return False
    entrypoint, cmd = command
    if entrypoint != list(_ENTRYPOINT) or len(cmd) != 4 or not all(isinstance(arg, str) for arg in cmd):
        return False
    encoded, commit, source_hash, release = cmd
    legacy_pin = (_LEGACY_SOURCE_COMMIT, _LEGACY_SOURCE_HASH)
    pins_by_release = {
        _LEGACY_NATIVE_RELEASE: legacy_pin,
        _LEGACY_SHARED_INSTALL_RELEASE: legacy_pin,
        _LEGACY_LOCAL_RUNTIME_RELEASE: legacy_pin,
        _LEGACY_AAC_RELEASE: (_LEGACY_AAC_SOURCE_COMMIT, _LEGACY_AAC_SOURCE_HASH),
    }
    if (pins_by_release.get(release) != (commit, source_hash)
            or release != env.get("AUDIOBOOK_WORKER_RELEASE")
            or release == _worker_command()[-1]
            or len(encoded) > 2 * _MAX_LEGACY_BOOTSTRAP_BYTES):
        return False
    try:
        decoder = zlib.decompressobj()
        source = decoder.decompress(base64.b64decode(encoded, validate=True), _MAX_LEGACY_BOOTSTRAP_BYTES)
    except (ValueError, zlib.error):
        return False
    if not decoder.eof or decoder.unused_data:
        return False
    fingerprint = sha256(b"\0".join((image.encode(), commit.encode(), source_hash.encode(), source)))
    return fingerprint.hexdigest() == release
