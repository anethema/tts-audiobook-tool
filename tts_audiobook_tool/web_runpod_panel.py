"""Runpod setup, preferences, credentials and the browser render lifecycle."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import gradio as gr

from tts_audiobook_tool.app_support.JsonSaveUtil import JsonArtifactType, JsonSaveUtil
from tts_audiobook_tool.constants import APP_USER_SUBDIR
from tts_audiobook_tool.web_api_keys import StoredApiKeyError, forget_api_key, has_api_key, load_api_key, save_api_key
from tts_audiobook_tool.web_runpod import (
    RunpodError, cancel_runpod_render, check_runpod_connection, refresh_runpod_render, resume_runpod_render,
    runpod_render_active, runpod_render_status, start_runpod_render,
)
from tts_audiobook_tool.web_runpod_client import MAX_PARALLEL_SUBMISSIONS, validate_endpoint_id
from tts_audiobook_tool.web_runpod_s3_settings import forget_s3_credentials, save_s3_credentials, saved_s3_status
from tts_audiobook_tool.web_runpod_setup import MAX_SETUP_WORKERS, setup_runpod


LOCAL = "local"
RUNPOD = "runpod"
BREEZE_MODEL_ID = "venv-breeze"
DEFAULT_PARALLEL_SUBMISSIONS = 2
_KEY_NAMESPACE = "runpod"
_KEY_SAVED = "Runpod API key saved for this endpoint."
_KEY_MISSING = "No Runpod API key saved for this endpoint."
_KEY_SESSION = "The pasted key is available in this browser session."
RUNPOD_CSS = """
#studio-runpod-controls { display: none; }
#studio-audiobook-generation:has(#studio-render-backend input[value="runpod"]:checked) #studio-runpod-controls {
    display: flex;
}
#studio-audiobook-generation:has(#studio-render-backend input[value="runpod"]:checked) .studio-local-render {
    display: none;
}
"""


def _key_location(endpoint_id: str) -> str:
    return f"https://api.runpod.ai/v2/{endpoint_id}/health"


def _validate_endpoint_for_key(endpoint_id: str, key: str) -> str:
    endpoint_id = validate_endpoint_id(endpoint_id)
    if key and key in endpoint_id:
        raise RunpodError("Put the API key in the Runpod API key field and enter an endpoint ID separately.")
    return endpoint_id


def runpod_credentials(endpoint_id: str, pasted_key: str | None) -> tuple[str, str]:
    endpoint = validate_endpoint_id(endpoint_id)
    key = (pasted_key or "").strip() or load_api_key(_key_location(endpoint), namespace=_KEY_NAMESPACE)
    if not key:
        raise RunpodError("Enter a Runpod API key or save a key for this endpoint.")
    return endpoint, key


def runpod_message(message: str, key: str) -> str:
    return message.replace(key, "[redacted]") if key else message


def render_runpod_book(session, voices, *, endpoint_id, api_key, cancel_event, on_telemetry, on_status,
                       resume=False, **options) -> str | None:
    """Submit or resume a saved render and collect results while the browser follows it."""
    if cancel_event.is_set():
        raise RunpodError("Generation stopped.")
    connection = {"endpoint_id": endpoint_id, "api_key": api_key}
    last_status = None

    def report(status):
        nonlocal last_status
        if status and status != last_status:
            on_status(runpod_message(status, api_key))
            last_status = status

    try:
        if resume:
            report(resume_runpod_render(session, **connection))
        else:
            report(start_runpod_render(
                session, voices, **connection, **options, on_telemetry=on_telemetry, cancel_event=cancel_event, on_status=report,
            ))
        while not cancel_event.is_set():
            status, output = refresh_runpod_render(
                session, **connection, on_telemetry=on_telemetry, cancel_event=cancel_event, on_status=report,
            )
            report(status)
            if cancel_event.is_set():
                break
            if not runpod_render_active(session):
                return output
            cancel_event.wait(2)
    except RunpodError as exc:
        if not cancel_event.is_set():
            raise
        report(str(exc))
    raise RunpodError(cancel_runpod_render(session, **connection))


@dataclass(frozen=True)
class _Preferences:
    backend: str = LOCAL
    endpoint_id: str = ""
    max_in_flight: int = DEFAULT_PARALLEL_SUBMISSIONS

    def __post_init__(self):
        if self.backend not in (LOCAL, RUNPOD):
            raise RunpodError("Choose Local or Runpod generation.")
        if self.endpoint_id != "":
            object.__setattr__(self, "endpoint_id", validate_endpoint_id(self.endpoint_id))
        if type(self.max_in_flight) is not int or not 1 <= self.max_in_flight <= MAX_PARALLEL_SUBMISSIONS:
            raise RunpodError(f"Set parallel submissions to a whole number from 1 to {MAX_PARALLEL_SUBMISSIONS}.")


def _preferences_path() -> Path:
    return Path.home() / APP_USER_SUBDIR / "web-runpod-preferences.json"


def _read_preferences() -> tuple[_Preferences, str]:
    path = _preferences_path()
    try:
        if path.is_symlink() or path.parent.is_symlink():
            raise OSError
        return _Preferences(**json.loads(path.read_text(encoding="utf-8"))), ""
    except FileNotFoundError:
        return _Preferences(), ""
    except (OSError, TypeError, ValueError):
        return _Preferences(), "Could not read saved rendering preferences."


def _save_preferences(**changes) -> None:
    path = _preferences_path()
    problem = "Could not save rendering preferences."
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.is_symlink() or path.parent.is_symlink():
            raise OSError
    except OSError:
        raise RunpodError(problem) from None
    if JsonSaveUtil.save(JsonArtifactType.PREFS, path, lambda: asdict(replace(_read_preferences()[0], **changes))):
        raise RunpodError(problem)


def _saved_key_status(endpoint_id: str) -> str:
    if not endpoint_id:
        return ""
    try:
        endpoint = validate_endpoint_id(endpoint_id)
        if has_api_key(_key_location(endpoint), namespace=_KEY_NAMESPACE):
            return _KEY_SAVED
    except RunpodError as exc:
        return str(exc)
    except StoredApiKeyError:
        return "Runpod API key storage is unavailable."
    return _KEY_MISSING


class RunpodPanel:
    def __init__(self):
        defaults, initial_error = _read_preferences()
        self.backend = gr.Radio(
            choices=[("Local", LOCAL), ("Runpod", RUNPOD)], value=defaults.backend, label="Render on", interactive=False,
            elem_id="studio-render-backend",
        )
        self.preference_status = gr.Textbox(
            label="Rendering preferences", value=initial_error, interactive=False, visible=bool(initial_error),
        )
        with gr.Column(elem_id="studio-runpod-controls", min_width=0), gr.Accordion("Runpod Serverless", open=True):
            self.key = gr.Textbox(label="Runpod API key", type="password", interactive=True)
            self.remember_key = gr.Checkbox(label="Remember API key", info="Encrypt the key for your Windows user.")
            gr.Markdown(
                "Set up Runpod finds or creates an endpoint for **Breeze TTS 2** and Whisper. New endpoints scale "
                "to zero GPU workers when idle. Setup can create a **50 GB regional network volume** that Runpod "
                "bills for even when no workers are running. Enter an existing volume in Advanced Runpod settings "
                "to reuse it."
            )
            self.setup = gr.Button("Set up Runpod", variant="primary")
            self.connection_status = gr.Textbox(label="Runpod setup and connection", interactive=False, visible=False)
            self.key_status = gr.Markdown(_saved_key_status(defaults.endpoint_id), elem_id="runpod-key-status")
            with gr.Accordion("Advanced Runpod settings", open=False):
                self.endpoint = gr.Textbox(
                    label="Runpod endpoint ID", value=defaults.endpoint_id, interactive=True,
                    info="Leave blank for automatic setup, or enter an existing queue endpoint ID.",
                )
                self.existing_volume = gr.Textbox(
                    label="Existing network volume (name or ID)", interactive=True,
                    info="Use this volume when setup needs to create an endpoint.",
                )
                self.max_workers = gr.Number(
                    label="Max workers", value=1, minimum=1, maximum=MAX_SETUP_WORKERS, precision=0, interactive=True,
                    info="Set the limit for a new endpoint or raise the limit on an endpoint managed by this app.",
                )
                self.parallel = gr.Number(
                    label="Parallel submissions", value=defaults.max_in_flight, minimum=1, maximum=MAX_PARALLEL_SUBMISSIONS,
                    precision=0, interactive=True, info="Number of requests this app can submit at once.",
                )
                with gr.Row():
                    self.save = gr.Button("Save settings and key", size="sm")
                    self.forget = gr.Button("Forget key", size="sm")
                    self.test = gr.Button("Test connection", size="sm")
                with gr.Accordion("Direct volume downloads", open=False):
                    gr.Markdown(
                        "Use a Runpod S3 API key with access to this endpoint's network volume. "
                        "Both values are encrypted for your Windows user."
                    )
                    self.s3_access_key = gr.Textbox(label="Runpod S3 access key ID", type="password", interactive=True)
                    self.s3_secret_key = gr.Textbox(label="Runpod S3 secret access key", type="password", interactive=True)
                    with gr.Row():
                        self.save_s3 = gr.Button("Save S3 credentials", size="sm")
                        self.forget_s3 = gr.Button("Forget S3 credentials", size="sm")
                    self.s3_status = gr.Markdown(saved_s3_status(defaults.endpoint_id))
            gr.Markdown(
                "Runpod uses this book's text, cast, and reference recordings. Submitted jobs continue if this app closes."
            )
            with gr.Row():
                self.resume = gr.Button("Resume saved Runpod render", size="sm", interactive=False)
                self.cancel = gr.Button("Cancel saved Runpod render", size="sm", interactive=False)
            self.saved_status = gr.Textbox(label="Saved Runpod render", interactive=False, visible=False)

    @property
    def inputs(self):
        return self.backend, self.endpoint, self.key, self.parallel

    @staticmethod
    def runpod_snapshot(session, backend):
        status = ""
        if session is not None and backend == RUNPOD:
            try:
                status = runpod_render_status(session)
            except RunpodError as exc:
                status = str(exc)
        return (
            gr.update(interactive=bool(status)), gr.update(interactive=bool(status)),
            gr.update(value=status, visible=bool(status)),
        )

    def bind(self, app, book):
        event = {"api_visibility": "private", "queue": False, "show_progress": "hidden"}

        def restore_runpod_preferences():
            saved, error = _read_preferences()
            return (
                gr.update(value=saved.backend, interactive=True), saved.endpoint_id, saved.max_in_flight,
                _saved_key_status(saved.endpoint_id),
                gr.update(value=error, visible=bool(error)),
                saved_s3_status(saved.endpoint_id),
            )

        def show_runpod_mode(backend):
            try:
                _save_preferences(backend=backend)
                error = ""
            except RunpodError as exc:
                error = str(exc)
            return gr.update(value=error, visible=bool(error))

        def configure_runpod(endpoint, key, max_workers, existing_volume, remember_key):
            pasted_key = (key or "").strip()
            secret = pasted_key
            try:
                endpoint = (endpoint or "").strip()
                if endpoint:
                    endpoint = _validate_endpoint_for_key(endpoint, secret)
                    if not secret:
                        _, secret = runpod_credentials(endpoint, None)
                if not secret:
                    raise RunpodError("Enter a Runpod API key to set up Runpod.")
                endpoint, message = setup_runpod(
                    secret, endpoint_id=endpoint, max_workers=max_workers, existing_volume=(existing_volume or "").strip(),
                )
                endpoint = _validate_endpoint_for_key(endpoint, secret)
            except (RunpodError, StoredApiKeyError) as exc:
                return gr.skip(), gr.skip(), gr.skip(), gr.update(value=runpod_message(str(exc), secret), visible=True)
            except Exception:
                return gr.skip(), gr.skip(), gr.skip(), gr.update(value="Could not set up Runpod.", visible=True)

            try:
                _save_preferences(endpoint_id=endpoint)
            except RunpodError as exc:
                message = f"{message} {exc}"

            key_update = gr.skip()
            session_key = bool(pasted_key)
            if remember_key and pasted_key:
                try:
                    save_api_key(_key_location(endpoint), secret, namespace=_KEY_NAMESPACE)
                    key_update = ""
                    session_key = False
                except StoredApiKeyError:
                    message = f"{message} Could not save the API key."
            key_status = _saved_key_status(endpoint)
            if session_key:
                key_status = f"{_KEY_SESSION} {key_status}"
            return endpoint, key_update, key_status, gr.update(value=runpod_message(message, secret), visible=True)

        def save_runpod_settings(endpoint, key, parallel):
            secret = (key or "").strip()
            try:
                settings = _Preferences(RUNPOD, _validate_endpoint_for_key(endpoint, secret), parallel)
                _save_preferences(endpoint_id=settings.endpoint_id, max_in_flight=settings.max_in_flight)
                if secret:
                    save_api_key(_key_location(settings.endpoint_id), secret, namespace=_KEY_NAMESPACE)
                message = "Saved Runpod settings."
            except (RunpodError, StoredApiKeyError) as exc:
                return gr.skip(), _saved_key_status(endpoint), gr.update(value=runpod_message(str(exc), secret), visible=True)
            return "", _saved_key_status(endpoint), gr.update(value=message, visible=True)

        def forget_runpod_key(endpoint):
            try:
                forget_api_key(_key_location(validate_endpoint_id(endpoint)), namespace=_KEY_NAMESPACE)
                message = "Forgot the Runpod API key for this endpoint."
            except (RunpodError, StoredApiKeyError) as exc:
                return gr.skip(), _saved_key_status(endpoint), gr.update(value=str(exc), visible=True)
            return "", _saved_key_status(endpoint), gr.update(value=message, visible=True)

        def save_runpod_s3_credentials(endpoint, access_key, secret_key):
            try:
                save_s3_credentials(endpoint, access_key, secret_key)
            except (RunpodError, StoredApiKeyError) as exc:
                return gr.skip(), gr.skip(), str(exc)
            return "", "", saved_s3_status(endpoint)

        def forget_runpod_s3_credentials(endpoint):
            try:
                message = forget_s3_credentials(endpoint)
            except (RunpodError, StoredApiKeyError) as exc:
                return gr.skip(), gr.skip(), str(exc)
            return "", "", message

        def test_runpod_connection(endpoint, key):
            secret = (key or "").strip()
            try:
                endpoint, secret = runpod_credentials(endpoint, key)
                message = check_runpod_connection(endpoint_id=endpoint, api_key=secret)
            except (RunpodError, StoredApiKeyError) as exc:
                message = str(exc)
            except Exception:
                message = "Could not check the Runpod endpoint."
            return gr.update(value=runpod_message(message, secret), visible=True)

        app.load(
            restore_runpod_preferences,
            outputs=[self.backend, self.endpoint, self.parallel, self.key_status, self.preference_status, self.s3_status],
            **event,
        )
        self.backend.input(show_runpod_mode, self.backend, self.preference_status, **event)
        self.endpoint.input(
            lambda endpoint: (_saved_key_status(endpoint), gr.update(value="", visible=False)),
            self.endpoint, [self.key_status, self.connection_status], **event,
        )
        self.setup.click(
            configure_runpod, [self.endpoint, self.key, self.max_workers, self.existing_volume, self.remember_key],
            [self.endpoint, self.key, self.key_status, self.connection_status], api_visibility="private", queue=True,
            show_progress="full", trigger_mode="once",
        )
        self.save.click(save_runpod_settings, [self.endpoint, self.key, self.parallel],
                        [self.key, self.key_status, self.connection_status], **event)
        self.forget.click(forget_runpod_key, self.endpoint, [self.key, self.key_status, self.connection_status], **event)
        self.test.click(test_runpod_connection, [self.endpoint, self.key], self.connection_status, **event)
        s3_outputs = [self.s3_access_key, self.s3_secret_key, self.s3_status]
        self.endpoint.change(lambda endpoint: ("", "", saved_s3_status(endpoint)), self.endpoint, s3_outputs, **event)
        self.save_s3.click(save_runpod_s3_credentials, [self.endpoint, self.s3_access_key, self.s3_secret_key], s3_outputs,
                           **event)
        self.forget_s3.click(forget_runpod_s3_credentials, self.endpoint, s3_outputs, **event)
        gr.on([book.change, self.backend.change], self.runpod_snapshot, [book, self.backend],
              [self.resume, self.cancel, self.saved_status], **event)

    def bind_refresh(self, event, book):
        event.then(
            self.runpod_snapshot, [book, self.backend], [self.resume, self.cancel, self.saved_status], api_visibility="private",
            queue=False, show_progress="hidden",
        )
