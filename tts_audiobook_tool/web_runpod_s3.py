"""Read rendered files from a Runpod network volume through its S3 API."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import hashlib
from io import BytesIO
import json
from pathlib import PureWindowsPath
import re
from threading import Event
import time
from urllib.parse import urlsplit

from tts_audiobook_tool.constants import PROJECT_SOUND_SEGMENTS_SUBDIR
from tts_audiobook_tool.web_runpod_client import RunpodError, validate_job_id


RUNPOD_S3_REGIONS = (
    "EU-CZ-1", "EU-RO-1", "EUR-IS-1", "EUR-NO-1", "US-CA-2", "US-GA-2", "US-IL-1", "US-KS-2",
    "US-MD-1", "US-MO-1", "US-MO-2", "US-NC-1", "US-NC-2", "US-NE-1", "US-WA-1",
)
MAX_ARTIFACT_BYTES = 128 * 1024**2
_MAX_MANIFEST_BYTES = 1024**2
_MAX_RECEIPT_BYTES = 256
_DOWNLOAD_WORKERS = 16
_CHUNK_BYTES = 256 * 1024
_ATTEMPTS = 3


class _MissingObject(RunpodError):
    pass


def valid_artifact_name(name):
    return (
        isinstance(name, str) and 0 < len(name) <= 240 and name == name.rstrip(". ")
        and not any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF or c in '/\\:"<>|?*' for c in name)
        and not PureWindowsPath(name).is_reserved()
    )


def _prefix(token):
    if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{32}", token):
        raise RunpodError("The Runpod render token is invalid.")
    return f"audiobook-render-v1/renders/{token}"


def check_collection_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise RunpodError("Runpod collection stopped.")


class RunpodS3Storage:
    def __init__(self, region: str, volume_id: str, access_key: str, secret_key: str):
        region = region.strip().upper() if isinstance(region, str) else ""
        volume_id = volume_id.strip() if isinstance(volume_id, str) else ""
        if region not in RUNPOD_S3_REGIONS:
            raise RunpodError("Choose a Runpod data center that supports the S3 API.")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", volume_id):
            raise RunpodError("Enter the Runpod Network Volume ID for S3 downloads.")
        keys = tuple(key.strip() if isinstance(key, str) else "" for key in (access_key, secret_key))
        if any(not key or any(not 33 <= ord(c) <= 126 for c in key) for key in keys):
            raise RunpodError("Enter a Runpod S3 access key and secret key.")
        try:
            from boto3.session import Session
            from botocore import exceptions as errors
            from botocore.config import Config
        except ImportError:
            raise RunpodError("Install the Gradio requirements to enable Runpod S3 downloads.") from None
        self._bucket = volume_id
        self._errors = errors
        host = f"s3api-{region.lower()}.runpod.io"
        try:
            self._client = Session().client(
                "s3", region_name=region, endpoint_url=f"https://{host}",
                aws_access_key_id=keys[0], aws_secret_access_key=keys[1], verify=True,
                config=Config(
                    signature_version="s3v4", s3={"addressing_style": "path"}, proxies={},
                    connect_timeout=5, read_timeout=15, max_pool_connections=_DOWNLOAD_WORKERS,
                    retries={"mode": "standard", "total_max_attempts": 1},
                ),
            )
        except errors.BotoCoreError:
            raise RunpodError("Could not initialize Runpod S3 downloads.") from None

        def check_endpoint(request, **_):
            url = urlsplit(request.url)
            if url.scheme != "https" or url.netloc != host:
                raise RunpodError("Runpod S3 attempted to use an unexpected storage endpoint.")

        self._client.meta.events.register("before-send.s3", check_endpoint)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._client.close()

    def _retry(self, operation, check_cancelled, *, object_request=False):
        errors = self._errors
        for attempt in range(_ATTEMPTS):
            check_cancelled()
            try:
                return operation()
            except errors.ClientError as error:
                status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                code = error.response.get("Error", {}).get("Code")
                if object_request and status == 404 and code == "NoSuchKey":
                    raise _MissingObject("An expected Runpod S3 object is missing.") from None
                if status in {401, 403, 404}:
                    raise RunpodError("Runpod S3 could not access the volume. Check the data center, volume ID and keys.") from None
                if status not in {408, 429, 500, 502, 503, 504} and code not in {"RequestTimeout", "SlowDown"}:
                    raise RunpodError("Runpod S3 rejected a storage request. Check the volume and S3 configuration.") from None
            except (errors.ConnectTimeoutError, errors.EndpointConnectionError, errors.ConnectionClosedError,
                    errors.ReadTimeoutError, errors.ResponseStreamingError, errors.IncompleteReadError):
                pass
            except errors.BotoCoreError:
                raise RunpodError("Runpod S3 could not read the volume. Check the storage connection.") from None
            if attempt < _ATTEMPTS - 1:
                check_cancelled()
                time.sleep(0.25 * 2**attempt)
        check_cancelled()
        raise RunpodError("Runpod S3 could not finish the download. Reconnect to retry collection.")

    def check_access(self, *, cancel_event=None):
        self._retry(lambda: self._client.head_bucket(Bucket=self._bucket),
                    lambda: check_collection_cancelled(cancel_event))

    def _copy_object(self, key, output, limit, check_cancelled, *, size=None, sha256=None):
        def copy():
            reply = self._client.get_object(Bucket=self._bucket, Key=key)
            with closing(reply["Body"]) as body:
                length = reply.get("ContentLength")
                if length is not None and (type(length) is not int or not 0 < length <= limit
                                           or size is not None and length != size):
                    raise RunpodError("Runpod S3 returned an invalid artifact size.")
                output.seek(0)
                output.truncate()
                digest = hashlib.sha256()
                received = 0
                while True:
                    check_cancelled()
                    chunk = body.read(min(_CHUNK_BYTES, limit - received + 1))
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > limit:
                        raise RunpodError("Runpod S3 returned an invalid artifact size.")
                    digest.update(chunk)
                    output.write(chunk)
                expected = size if size is not None else length
                if expected is not None and received != expected:
                    raise self._errors.IncompleteReadError(actual_bytes=received, expected_bytes=expected)
                if sha256 is not None and digest.hexdigest() != sha256:
                    raise RunpodError("Runpod S3 returned an artifact with a mismatched checksum.")

        self._retry(copy, check_cancelled, object_request=True)

    def _read_document(self, key, limit, cancel_event):
        with BytesIO() as output:
            try:
                self._copy_object(key, output, limit, lambda: check_collection_cancelled(cancel_event))
            except _MissingObject:
                return None
            return output.getvalue()

    def read_manifest(self, token, *, cancel_event=None):
        return self._read_document(f"{_prefix(token)}/artifacts.json", _MAX_MANIFEST_BYTES, cancel_event)

    def read_receipt(self, token, attempt, *, cancel_event=None):
        if attempt is not None and (not isinstance(attempt, str) or not re.fullmatch(r"[0-9a-f]{32}", attempt)):
            raise RunpodError("The saved Runpod attempt ID is invalid.")
        name = "receipt.json" if attempt is None else f"receipt-{attempt}.json"
        data = self._read_document(f"{_prefix(token)}/{name}", _MAX_RECEIPT_BYTES, cancel_event)
        if data is None:
            return None
        try:
            return validate_job_id(json.loads(data))
        except (ValueError, RecursionError):
            raise RunpodError("Runpod S3 returned an invalid submission receipt.") from None

    def download_artifacts(self, token, entries, folder, *, cancel_event=None):
        prefix = f"{_prefix(token)}/{PROJECT_SOUND_SEGMENTS_SUBDIR}"
        stopped = Event()

        def check_cancelled():
            check_collection_cancelled(stopped)
            check_collection_cancelled(cancel_event)

        def download(entry):
            _, name, size, digest = entry
            check_cancelled()
            if not valid_artifact_name(name) or type(size) is not int or not 0 < size <= MAX_ARTIFACT_BYTES:
                raise RunpodError("The Runpod manifest contains an invalid artifact.")
            with (folder / name).open("w+b") as output:
                self._copy_object(f"{prefix}/{name}", output, size, check_cancelled, size=size, sha256=digest)

        with ThreadPoolExecutor(max_workers=_DOWNLOAD_WORKERS) as executor:
            futures = [executor.submit(download, entry) for entry in entries]
            try:
                for future in as_completed(futures):
                    future.result()
            finally:
                stopped.set()
                for future in futures:
                    future.cancel()
