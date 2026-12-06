"""Runpod preferences, credential controls and the browser render lifecycle."""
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


LOCAL = "local"
RUNPOD = "runpod"
BREEZE_MODEL_ID = "venv-breeze"
DEFAULT_PARALLEL_SUBMISSIONS = 2
_KEY_NAMESPACE = "runpod"
_KEY_SAVED = "Runpod API key saved for this endpoint."
_KEY_MISSING = "No Runpod API key saved for this endpoint."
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
                session, voices, **connection, **options, on_telemetry=on_telemetry, cancel_event=cancel_event,
            ))
        while not cancel_event.is_set():
            status, output = refresh_runpod_render(
                session, **connection, on_telemetry=on_telemetry, cancel_event=cancel_event,
            )
            report(status)
            if cancel_event.is_set():
                break
            if not runpod_render_active(session):
                return output
            cancel_event.wait(2)
    except RunpodError:
        if not cancel_event.is_set():
            raise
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
    try:
        if endpoint_id:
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
            gr.Markdown(
                "Your endpoint runs **Breeze TTS 2** and Whisper using this book's text, cast, and reference recordings. "
                "Submitted jobs continue if this app closes."
            )
            self.endpoint = gr.Textbox(label="Runpod endpoint ID", value=defaults.endpoint_id, interactive=True)
            self.key = gr.Textbox(label="Runpod API key", type="password", interactive=True)
            self.parallel = gr.Number(
                label="Parallel submissions", value=defaults.max_in_flight, minimum=1, maximum=MAX_PARALLEL_SUBMISSIONS,
                precision=0, interactive=True, info="Your endpoint's worker limit controls GPU concurrency.",
            )
            with gr.Row():
                self.save = gr.Button("Save settings and key", size="sm")
                self.forget = gr.Button("Forget key", size="sm")
                self.test = gr.Button("Test connection", size="sm")
            self.key_status = gr.Markdown(_saved_key_status(defaults.endpoint_id), elem_id="runpod-key-status")
            self.connection_status = gr.Textbox(label="Runpod connection", interactive=False, visible=False)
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
            )

        def show_runpod_mode(backend):
            try:
                _save_preferences(backend=backend)
                error = ""
            except RunpodError as exc:
                error = str(exc)
            return gr.update(value=error, visible=bool(error))

        def save_runpod_settings(endpoint, key, parallel):
            try:
                settings = _Preferences(RUNPOD, validate_endpoint_id(endpoint), parallel)
                _save_preferences(endpoint_id=settings.endpoint_id, max_in_flight=settings.max_in_flight)
                if key and key.strip():
                    save_api_key(_key_location(settings.endpoint_id), key, namespace=_KEY_NAMESPACE)
                message = "Saved Runpod settings."
            except (RunpodError, StoredApiKeyError) as exc:
                return gr.skip(), _saved_key_status(endpoint), gr.update(value=str(exc), visible=True)
            return "", _saved_key_status(endpoint), gr.update(value=message, visible=True)

        def forget_runpod_key(endpoint):
            try:
                forget_api_key(_key_location(validate_endpoint_id(endpoint)), namespace=_KEY_NAMESPACE)
                message = "Forgot the Runpod API key for this endpoint."
            except (RunpodError, StoredApiKeyError) as exc:
                return gr.skip(), _saved_key_status(endpoint), gr.update(value=str(exc), visible=True)
            return "", _saved_key_status(endpoint), gr.update(value=message, visible=True)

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
            outputs=[self.backend, self.endpoint, self.parallel, self.key_status, self.preference_status], **event,
        )
        self.backend.input(show_runpod_mode, self.backend, self.preference_status, **event)
        self.endpoint.input(
            lambda endpoint: (_saved_key_status(endpoint), gr.update(value="", visible=False)),
            self.endpoint, [self.key_status, self.connection_status], **event,
        )
        self.save.click(save_runpod_settings, [self.endpoint, self.key, self.parallel],
                        [self.key, self.key_status, self.connection_status], **event)
        self.forget.click(forget_runpod_key, self.endpoint, [self.key, self.key_status, self.connection_status], **event)
        self.test.click(test_runpod_connection, [self.endpoint, self.key], self.connection_status, **event)
        gr.on([book.change, self.backend.change], self.runpod_snapshot, [book, self.backend],
              [self.resume, self.cancel, self.saved_status], **event)

    def bind_refresh(self, event, book):
        event.then(
            self.runpod_snapshot, [book, self.backend], [self.resume, self.cancel, self.saved_status], api_visibility="private",
            queue=False, show_progress="hidden",
        )
