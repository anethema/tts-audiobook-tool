"""Store Runpod S3 download credentials for the selected endpoint."""
from __future__ import annotations

import argparse
from base64 import b64decode, urlsafe_b64encode
from getpass import GetPassWarning, getpass
import re
import sys
import warnings

from tts_audiobook_tool.web_api_keys import StoredApiKeyError, forget_api_key, has_api_key, load_api_key, save_api_key
from tts_audiobook_tool.web_runpod_client import RunpodError, validate_endpoint_id


_NAMESPACE = "runpod-s3"
_CREDENTIAL = re.compile(r"[!-~]+")
_SAVED = "Runpod S3 credentials saved for this endpoint."
_MISSING = "No Runpod S3 credentials saved for this endpoint."
_FORGOTTEN = "Forgot the Runpod S3 credentials for this endpoint."


def _key_location(endpoint_id: str) -> str:
    return f"https://api.runpod.ai/v2/{validate_endpoint_id(endpoint_id)}/health"


def save_s3_credentials(endpoint_id: str, access_key: str | None, secret_key: str | None) -> bool:
    """Atomically replace both values, or preserve the saved pair when both inputs are blank."""
    endpoint = _key_location(endpoint_id)
    access_key = (access_key or "").strip()
    secret_key = (secret_key or "").strip()
    if not access_key and not secret_key:
        return False
    if not _CREDENTIAL.fullmatch(access_key) or not _CREDENTIAL.fullmatch(secret_key):
        raise RunpodError("Enter both Runpod S3 credentials without spaces.")
    # Keep the pair in one encrypted record so a reader never sees a partial update.
    payload = urlsafe_b64encode(f"{access_key}\n{secret_key}".encode("ascii")).decode("ascii")
    save_api_key(endpoint, payload, namespace=_NAMESPACE)
    return True


def load_s3_credentials(endpoint_id: str) -> tuple[str, str] | None:
    """Read the current pair from encrypted storage on each call."""
    payload = load_api_key(_key_location(endpoint_id), namespace=_NAMESPACE)
    if not payload:
        return None
    try:
        access_key, secret_key = b64decode(payload, altchars=b"-_", validate=True).decode("ascii").split("\n")
        if _CREDENTIAL.fullmatch(access_key) and _CREDENTIAL.fullmatch(secret_key):
            return access_key, secret_key
    except ValueError:
        pass
    raise StoredApiKeyError("Could not read the saved Runpod S3 credentials.")


def forget_s3_credentials(endpoint_id: str) -> str:
    forget_api_key(_key_location(endpoint_id), namespace=_NAMESPACE)
    return _FORGOTTEN


def saved_s3_status(endpoint_id: str) -> str:
    if not endpoint_id:
        return "Enter a Runpod endpoint ID to save S3 credentials."
    try:
        return _SAVED if has_api_key(_key_location(endpoint_id), namespace=_NAMESPACE) else _MISSING
    except RunpodError as exc:
        return str(exc)
    except StoredApiKeyError:
        return "Runpod S3 credential storage is unavailable."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Save Runpod S3 download credentials for this app.")
    parser.add_argument("--endpoint", help="Runpod endpoint ID. Defaults to the saved rendering preference.")
    parser.add_argument("--forget", action="store_true", help="Remove the saved Runpod S3 credentials.")
    args = parser.parse_args(argv)
    endpoint = args.endpoint
    if endpoint is None:
        from tts_audiobook_tool.web_runpod_panel import _read_preferences

        preferences, error = _read_preferences()
        if error:
            print(error, file=sys.stderr)
            return 1
        endpoint = preferences.endpoint_id
    try:
        endpoint = validate_endpoint_id(endpoint)
        if args.forget:
            print(forget_s3_credentials(endpoint))
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error", GetPassWarning)
                access_key = getpass("Runpod S3 access key ID: ")
                secret_key = getpass("Runpod S3 secret access key: ")
            if save_s3_credentials(endpoint, access_key, secret_key):
                print(_SAVED)
            else:
                print(saved_s3_status(endpoint))
    except (EOFError, GetPassWarning, KeyboardInterrupt):
        print("Enter Runpod S3 credentials in an interactive terminal with input hiding enabled.", file=sys.stderr)
        return 1
    except (RunpodError, StoredApiKeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
