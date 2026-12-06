import asyncio
import json
from secrets import token_urlsafe

import pytest

gr = pytest.importorskip("gradio", minversion="6.17.3")

from test_gradio_voice_workflow import VoiceApp
from tts_audiobook_tool import gradio_app, web_api_keys, web_runpod_panel
from tts_audiobook_tool.generation_events import BookRenderTelemetry


@pytest.fixture
def runpod_ui(tmp_path, monkeypatch):
    preference_path = tmp_path / "runpod.json"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [])
    monkeypatch.setattr(web_runpod_panel, "_preferences_path", lambda: preference_path)
    monkeypatch.setattr(web_api_keys, "_storage_directory", lambda: tmp_path / "keys")
    return preference_path


def test_runpod_preferences_and_key_are_separate_from_draft_and_llm(runpod_ui, tmp_path, monkeypatch):
    endpoint = "render-endpoint"
    key = token_urlsafe(24)
    ciphertext = b"protected key fixture"
    checks = []

    def protect(method, _digest, data):
        if method == "Protect":
            assert data == key.encode("ascii")
            return ciphertext
        assert method == "Unprotect" and data == ciphertext
        return key.encode("ascii")

    def check(*, endpoint_id, api_key):
        checks.append((endpoint_id, api_key))
        return f"Health check passed. {api_key}"

    monkeypatch.setattr(web_api_keys, "_run_dpapi", protect)
    monkeypatch.setattr(web_runpod_panel, "check_runpod_connection", check)

    async def exercise():
        ui = VoiceApp()
        mode = ui.event("show_runpod_mode")
        (mode_status,), = await ui.run(mode, "runpod")
        assert mode_status["visible"] is False

        save = ui.event("save_runpod_settings")
        (cleared, saved_status, _), = await ui.run(save, endpoint, key, 4)
        assert cleared == ""
        assert "saved for this endpoint" in saved_status
        assert save.inputs[1].type == "password"
        assert not web_api_keys.has_api_key(f"https://api.runpod.ai/v2/{endpoint}/health")
        ciphertexts = list((tmp_path / "keys").iterdir())
        assert len(ciphertexts) == 1 and ciphertexts[0].read_bytes() == ciphertext
        assert key not in runpod_ui.read_text(encoding="utf-8")
        assert json.loads(runpod_ui.read_text(encoding="utf-8")) == {
            "backend": "runpod", "endpoint_id": endpoint, "max_in_flight": 4,
        }

        draft = ui.event("save_before_job")
        assert all(component not in draft.inputs for component in save.inputs)
        assert save.api_visibility == "private"
        reopened = VoiceApp()
        mode, restored_endpoint, limit, saved_status, *_ = (await reopened.run(reopened.event("restore_runpod_preferences")))[0]
        assert mode["value"] == "runpod" and mode["interactive"] is True
        assert (restored_endpoint, limit) == (endpoint, 4)
        assert "saved for this endpoint" in saved_status

        test = reopened.event("test_runpod_connection")
        (checked,), = await reopened.run(test, endpoint, "")
        assert checked["visible"] and "Health check passed" in checked["value"]
        assert key not in checked["value"]
        _, forgotten_status, _ = (await reopened.run(reopened.event("forget_runpod_key"), endpoint))[0]
        assert "No Runpod API key" in forgotten_status
        (missing,), = await reopened.run(test, endpoint, "")
        assert "Enter a Runpod API key" in missing["value"]
        assert list((tmp_path / "keys").iterdir()) == []

    asyncio.run(exercise())
    assert checks == [(endpoint, key)]


def test_runpod_render_and_resume_follow_shared_progress_and_download(runpod_ui, tmp_path, monkeypatch):
    endpoint = "render-endpoint"
    key = token_urlsafe(24)
    output = tmp_path / "audiobook.abr.m4b"
    output.write_bytes(b"audiobook fixture")
    events = []

    def start(session, voices, **options):
        events.append("start")
        assert session.book.phrase_groups[0].text.strip() == "The boat drifted past."
        assert "NARRATOR" in voices
        assert options["api_key"] == key and options["endpoint_id"] == endpoint
        assert options["max_in_flight"] == 3
        assert options["validate_audio"] and options["performance_cues"] and options["auto_concat"]
        assert options["first_line"] == 1 and options["last_line"] is None
        options["on_telemetry"](BookRenderTelemetry(0, 1))
        return "Started the Runpod render."

    def refresh(session, **options):
        events.append("refresh")
        assert options["api_key"] == key and options["endpoint_id"] == endpoint
        options["on_telemetry"](BookRenderTelemetry(1, 1))
        return f"Collected audiobook. {key}", str(output)

    def resume(session, **options):
        events.append("resume")
        assert options == {"endpoint_id": endpoint, "api_key": key}
        return "Resumed the Runpod render."

    def cancel(session, **options):
        events.append("cancel")
        assert options == {"endpoint_id": endpoint, "api_key": key}
        return "Cancellation requested for submitted jobs."

    monkeypatch.setattr(web_runpod_panel, "start_runpod_render", start)
    monkeypatch.setattr(web_runpod_panel, "refresh_runpod_render", refresh)
    monkeypatch.setattr(web_runpod_panel, "resume_runpod_render", resume)
    monkeypatch.setattr(web_runpod_panel, "runpod_render_active", lambda _: False)
    monkeypatch.setattr(gradio_app, "cancel_runpod_render", cancel)
    monkeypatch.setattr(gradio_app, "render_model_book", lambda *a, **kw: pytest.fail("Invoked a local worker"))

    async def exercise():
        ui = VoiceApp()
        imported = ui.event("load_book")
        ui.values[imported.inputs[2]._id] = "manual"
        ui.values[imported.inputs[4]._id] = "The boat drifted past."
        await ui.run(imported)
        generate = ui.event("generate_audiobook")
        resume_event = ui.event("resume_runpod_audiobook")
        for component, value in zip(resume_event.inputs[1:], ("runpod", endpoint, key), strict=True):
            ui.values[component._id] = value
        parallel = next(component for component in generate.inputs if getattr(component, "label", "") == "Parallel submissions")
        ui.values[parallel._id] = 3

        for event in (generate, resume_event):
            started, completed = await ui.run(event)
            assert started[2]["interactive"] is True
            assert completed[0]["value"] == gradio_app.AUDIOBOOK_READY
            assert completed[1]["visible"] and completed[1]["value"]["orig_name"] == output.name
            assert completed[2]["interactive"] is False
        (activity, *_), = await ui.run(ui.event("refresh_activity"))
        assert "Collected audiobook" in activity and key not in activity
        (cancelled,), = await ui.run(ui.event("cancel_saved_runpod_render"))
        assert "Cancellation requested" in cancelled["value"]

    asyncio.run(exercise())
    assert events == ["start", "refresh", "resume", "refresh", "cancel"]
