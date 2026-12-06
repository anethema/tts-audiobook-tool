import os
from pathlib import Path
from urllib.parse import quote

import gradio as gr
from gradio.routes import App
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient, WebSocketDisconnect

from tts_audiobook_tool import web_local_access
from tts_audiobook_tool.web_local_access import LocalWebAccess
from tts_audiobook_tool.web_reader import reader_mount


@pytest.fixture
def local_app(tmp_path, monkeypatch):
    cache = tmp_path / "this-app-cache"
    cache.mkdir()
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(cache))
    monkeypatch.setenv("GRADIO_EXAMPLES_CACHE", str(tmp_path / "examples"))
    with gr.Blocks(analytics_enabled=False) as blocks:
        gr.File()
    blocks.theme = gr.themes.Default()
    blocks.max_file_size = 2 * 1000**3
    blocks.config = blocks.get_config_file()
    return App.create_app(blocks, app_kwargs={
        "routes": [reader_mount()],
        "middleware": [Middleware(LocalWebAccess, cache=cache)],
    })


def test_loopback_browser_and_native_requests_reach_gradio_and_reader(local_app):
    with TestClient(local_app, base_url="http://localhost:7862") as client:
        assert client.get("/").status_code == 200
        assert client.get("/config", headers={"Origin": "http://localhost:7862"}).status_code == 200
        page = client.get("/reader/", headers={"Sec-Fetch-Site": "same-origin"})
        assert page.status_code == 200
        assert page.headers["content-security-policy"] == "frame-ancestors 'none'"
        assert page.headers["x-content-type-options"] == "nosniff"
        assert client.get("/", headers={
            "Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Dest": "document", "Sec-Fetch-User": "?1", "Referer": "https://example.invalid/",
        }).status_code == 200
        assert client.get("/config", headers={"Host": "[::1]:7862", "Origin": "http://[::1]:7862"}).status_code == 200


@pytest.mark.parametrize("headers", [
    {"Host": "example.invalid:7862"},
    {"Origin": "http://localhost:7863"},
    {"Origin": "null"},
    {"Sec-Fetch-Site": "cross-site"},
    {"Referer": "https://example.invalid/"},
    {"X-Forwarded-Host": "example.invalid"},
])
def test_requests_outside_the_loopback_origin_never_reach_gradio(local_app, headers):
    with TestClient(local_app, base_url="http://localhost:7862") as client:
        assert client.get("/config", headers=headers).status_code == 403


def test_gradio_upload_and_range_response_stay_inside_the_app_cache(local_app, tmp_path):
    examples = tmp_path / "examples"
    examples.mkdir()
    outside = examples / "unrelated.txt"
    outside.write_bytes(b"outside the app cache")
    with TestClient(local_app, base_url="http://127.0.0.1:7862") as client:
        upload = client.post("/gradio_api/upload", files={"files": ("sample.flac", b"fLaC/sample")})
        assert upload.status_code == 200
        saved_path, = upload.json()
        assert Path(saved_path).parent.parent == tmp_path / "this-app-cache"
        for prefix in ("/gradio_api/file=", "/gradio_api/file/"):
            media = client.get(prefix + quote(saved_path, safe="/"), headers={"Range": "bytes=0-3"})
            assert media.status_code == 206
            assert media.content == b"fLaC"
            assert client.get(prefix + quote(str(outside), safe="/")).status_code == 404


def test_local_websocket_requests_keep_their_native_protocol(tmp_path):
    async def socket(websocket):
        await websocket.accept()
        await websocket.send_text("connected")
        await websocket.close()

    app = Starlette(routes=[WebSocketRoute("/socket", socket)], middleware=[Middleware(LocalWebAccess, cache=tmp_path)])
    with TestClient(app, base_url="http://localhost:7862") as client:
        with client.websocket_connect("ws://localhost:7862/socket", headers={"Origin": "http://localhost:7862"}) as ws:
            assert ws.receive_text() == "connected"
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("ws://localhost:7862/socket", headers={"Origin": "http://localhost:7863"}):
                pytest.fail("Accepted another origin.")


def test_browser_cache_reuses_entries_on_the_same_port_and_prunes_only_its_stale_files(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    cache = web_local_access.browser_cache_for_port(7862)
    other_cache = web_local_access.browser_cache_for_port(7863)
    assert web_local_access.browser_cache_for_port(7862) == cache != other_cache
    first, second = [root / ("a" * 64) / "book.m4b" for root in (cache, other_cache)]
    for path in (first, second):
        path.parent.mkdir()
        path.write_bytes(b"book audio")
    web_local_access.prune_browser_cache(cache)
    assert first.is_file() and second.is_file()
    monkeypatch.setattr(web_local_access, "time", lambda: first.stat().st_ctime + 2 * 86_400)
    web_local_access.prune_browser_cache(cache)
    assert not first.exists() and second.is_file()

    if os.name == "posix":
        cache.chmod(0o755)
        with pytest.raises(OSError, match="private directory"):
            web_local_access.browser_cache_for_port(7862)
