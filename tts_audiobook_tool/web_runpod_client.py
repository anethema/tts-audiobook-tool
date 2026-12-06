"""Credential-scoped client for Runpod queue-based endpoints."""
from __future__ import annotations

import re
import time

import requests


MAX_PARALLEL_SUBMISSIONS = 32
JOB_TTL_SECONDS = 7 * 24 * 3600
_BUSY = {"IN_QUEUE", "IN_PROGRESS"}
_STAGE_RETRYABLE = {"FAILED", "CANCELLED", "TIMED_OUT", "EXPIRED"}
_STAGE_WAIT_SECONDS = 30 * 60


class RunpodError(ValueError):
    """Safe to show in the browser. Provider errors can contain private input."""


class SubmissionRejected(RunpodError):
    """The queue rejected a request before admitting the job."""


def validate_endpoint_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,63}", value.strip()):
        raise RunpodError("Enter a Runpod queue-based endpoint ID.")
    return value.strip()


def validate_job_id(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,159}", value):
        raise RunpodError("Runpod returned an invalid job ID.")
    return value


class RunpodClient:
    def __init__(self, endpoint_id: str, api_key: str):
        self.endpoint_id = validate_endpoint_id(endpoint_id)
        if not isinstance(api_key, str) or not api_key.strip() or any(c.isspace() for c in api_key.strip()):
            raise RunpodError("Enter a Runpod API key for this endpoint.")
        self._key = api_key.strip()

    def _request(self, method, operation, *, body=None, timeout=30, allow_missing=False):
        url = f"https://api.runpod.ai/v2/{self.endpoint_id}/{operation}"
        for attempt in range(4):
            try:
                # A netrc entry, automatic redirect, or client-level retry must
                # never redirect credentials or implicitly replay a charged POST.
                with requests.Session() as session:
                    session.trust_env = False
                    reply = session.request(
                        method, url, headers={"Authorization": f"Bearer {self._key}"}, json=body,
                        timeout=(10, timeout), allow_redirects=False,
                    )
            except requests.RequestException:
                raise RunpodError("Runpod could not be reached. The saved render can be reconnected.") from None
            if reply.status_code == 404 and allow_missing:
                return {"status": "EXPIRED"}
            if reply.status_code == 429 and attempt < 3:
                time.sleep(2 ** attempt)
                continue
            if not 200 <= reply.status_code < 300:
                if operation == "run" and reply.status_code in {400, 401, 403, 404, 413, 422, 429}:
                    raise SubmissionRejected(f"Runpod rejected the submission (HTTP {reply.status_code}).")
                raise RunpodError(f"Runpod returned HTTP {reply.status_code}. Check the endpoint and API key.")
            try:
                result = reply.json()
                if not isinstance(result, dict):
                    raise ValueError
                return result
            except ValueError:
                raise RunpodError("Runpod returned an unreadable response.") from None

    def health(self):
        result = self._request("GET", "health")
        if not isinstance(result.get("workers"), dict) or not isinstance(result.get("jobs"), dict):
            raise RunpodError("The endpoint did not return queue and worker health.")

    def submit(self, payload: dict) -> str:
        result = self._request("POST", "run", body={
            "input": payload, "policy": {"ttl": JOB_TTL_SECONDS * 1000, "executionTimeout": 2 * 3600 * 1000},
        })
        return validate_job_id(result.get("id"))

    def status(self, job_id: str, *, timeout=30):
        return self._request("GET", f"status/{validate_job_id(job_id)}", timeout=timeout, allow_missing=True)

    def cancel(self, job_id: str):
        self._request("POST", f"cancel/{validate_job_id(job_id)}", allow_missing=True)

    def invoke(self, payload: dict, *, cancel_event=None, on_status=None,
               stage_job_id=None, on_stage_job=None) -> dict:
        staging = payload.get("action") == "stage"
        if cancel_event is not None and cancel_event.is_set():
            raise RunpodError("Generation stopped.")
        start = time.monotonic()
        operation, timeout = ("runsync?wait=2000", 10) if staging else ("runsync?wait=60000", 75)
        result = None
        if staging and stage_job_id is not None:
            result = self.status(stage_job_id, timeout=timeout)
            status, output = result.get("status"), result.get("output")
            if (status in _STAGE_RETRYABLE or
                    (status == "COMPLETED" and (not isinstance(output, dict) or "error" in output))):
                if on_stage_job:
                    on_stage_job(None)
                result = None
                stage_job_id = None
        if result is None:
            if cancel_event is not None and cancel_event.is_set():
                raise RunpodError("Generation stopped.")
            result = self._request("POST", operation, body={"input": payload}, timeout=timeout)
            if staging and result.get("id") is not None:
                stage_job_id = validate_job_id(result["id"])
                if on_stage_job:
                    on_stage_job(stage_job_id)
        deadline = start + _STAGE_WAIT_SECONDS if staging else time.monotonic() + 300
        if result.get("status") in _BUSY:
            job_id = stage_job_id if stage_job_id is not None else validate_job_id(result.get("id"))
            if staging and on_status is not None:
                on_status("Waiting for a Runpod worker to prepare the book. A cold start can take several minutes.")
            try:
                while result.get("status") in _BUSY:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        if staging:
                            raise RunpodError(
                                f"Runpod is still preparing the book after 30 minutes. Check job {job_id} and the worker "
                                "logs in Runpod before resuming the saved render."
                            )
                        break
                    delay = min(5 if staging else 2, remaining)
                    if cancel_event is None:
                        time.sleep(delay)
                    elif cancel_event.wait(delay):
                        raise RunpodError("Stopped preparing the book on Runpod.")
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        result = self.status(job_id, timeout=min(timeout if staging else 30, remaining))
            except RunpodError:
                if cancel_event is not None and cancel_event.is_set():
                    try:
                        self.cancel(job_id)
                    except RunpodError:
                        raise RunpodError(
                            f"Could not confirm cancellation of Runpod storage job {job_id}. Check the Runpod queue."
                        ) from None
                    if staging and on_stage_job:
                        on_stage_job(None)
                raise
        output = result.get("output")
        if result.get("status") != "COMPLETED" or not isinstance(output, dict) or "error" in output:
            raise RunpodError("The Runpod worker could not complete the storage request. Check its logs and volume mount.")
        return output


def check_runpod_connection(*, endpoint_id: str, api_key: str) -> str:
    RunpodClient(endpoint_id, api_key).health()
    return "Connected to the Runpod endpoint."
