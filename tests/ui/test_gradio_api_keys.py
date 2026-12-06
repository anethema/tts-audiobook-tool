import asyncio

import pytest

gr = pytest.importorskip("gradio", minversion="6.17.3")
from gradio.state_holder import SessionState

from tts_audiobook_tool import gradio_app, web_api_keys


def test_saved_llm_key_status_tracks_endpoint_and_storage(tmp_path, monkeypatch):
    storage = tmp_path / "keys"
    endpoint = gradio_app.DEFAULT_LLM_ENDPOINT
    other_endpoint = "https://example.com/v1/chat/completions"
    key = "sk-synthetic-key"

    def protect_only(method, _digest, data):
        assert method == "Protect"
        assert data == key.encode("ascii")
        return b"synthetic ciphertext"

    monkeypatch.setattr(web_api_keys, "_storage_directory", lambda: storage)
    monkeypatch.setattr(web_api_keys, "_run_dpapi", protect_only)
    web_api_keys.save_api_key(endpoint, key)

    app = gradio_app.build_app()
    app.has_launched = True
    state = SessionState(app)
    status_config = next(
        component for component in app.config["components"] if component["props"].get("elem_id") == "llm-key-status"
    )
    key_config = next(
        component for component in app.config["components"] if component["props"].get("label") == "LLM API key"
    )
    present = "**LLM key saved for this endpoint.**"
    missing = "**No LLM key saved for this endpoint.**"
    assert status_config["props"]["value"] == present
    assert not key_config["props"].get("value")

    async def run(name, event, *inputs):
        fn = next(fn for fn in app.fns.values() if fn.name == name and any(kind == event for _, kind in fn.targets))
        if event in {"load", "change"}:
            assert fn.queue is False
        result = await app.process_api(fn, list(inputs), state)
        return result["data"]

    async def exercise():
        assert await run("saved_key_status", "load", endpoint) == [present]
        assert await run("saved_key_status", "change", other_endpoint) == [missing]
        assert await run("save_llm_key", "click", other_endpoint, key) == ["", present]
        skipped, feedback = await run("save_llm_key", "click", other_endpoint, "")
        assert skipped == gr.skip()
        assert present in feedback and "Paste a valid API key" in feedback
        assert await run("forget_llm_key", "click", other_endpoint) == [missing]
        assert await run("saved_key_status", "change", endpoint) == [present]
        assert await run("forget_llm_key", "click", endpoint) == [missing]
        assert await run("saved_key_status", "load", endpoint) == [missing]

    asyncio.run(exercise())


def test_saved_llm_key_status_reports_inaccessible_storage(tmp_path, monkeypatch):
    obstructed_storage = tmp_path / "keys"
    obstructed_storage.touch()
    monkeypatch.setattr(web_api_keys, "_storage_directory", lambda: obstructed_storage)

    app = gradio_app.build_app()
    status_config = next(
        component for component in app.config["components"] if component["props"].get("elem_id") == "llm-key-status"
    )
    assert "Saved LLM key status unavailable" in status_config["props"]["value"]
