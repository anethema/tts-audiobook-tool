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
_SOURCE_COMMIT = "11cf75e1f121f87f1b9a408c50fe92dda3913812"
_SOURCE_HASH = "fcf5a08ea3183418a84eb5a520b314dd32f222fce348758ecb6e871cbd823ad0"
_ENTRYPOINT = (
    "/usr/bin/python3.12", "-I", "-u", "-c",
    "import base64,sys,zlib;exec(zlib.decompress(base64.b64decode(sys.argv.pop(1))))",
)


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


def matches_worker_release(endpoint: dict[str, Any]) -> bool:
    """Determine whether the endpoint runs the currently supported worker release."""
    if endpoint.get("image") != _IMAGE:
        return False
    if "entrypoint" in endpoint and "cmd" in endpoint:
        command = endpoint
    else:
        try:
            command = json.loads(endpoint.get("args", ""))
        except (TypeError, ValueError):
            return False
    return (isinstance(command, dict) and command.get("entrypoint") == list(_ENTRYPOINT)
            and command.get("cmd") == list(_worker_command()))
