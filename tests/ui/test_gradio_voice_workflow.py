import asyncio
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import Event
import wave

import pytest

gr = pytest.importorskip("gradio", minversion="6.17.3")
from gradio.state_holder import SessionState

from tts_audiobook_tool import (
    gradio_app, web_analysis_recovery, web_line_voice_panel, web_playback_panel, web_projects, web_series_cast,
    web_voice_panel, web_voices,
)
from tts_audiobook_tool.app_types import Book, BookSection, RoomReverb
from tts_audiobook_tool.app_types.book_serialization import save_book_to_project_text_file
from tts_audiobook_tool.app_types.delivery_cue import DeliveryCue
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.constants import AAC_BITRATE_DEFAULT, AAC_BITRATES, PROJECT_TEXT_FILE_NAME
from tts_audiobook_tool.generation_events import BookRenderTelemetry
from tts_audiobook_tool.speaker_assign.attribution import AttributionsFile, RangeAttribution, UtteranceAttribution
from tts_audiobook_tool.speaker_assign.roster import NEUTRAL_CHARACTER_VOICE_DIRECTION, Roster, RosterCharacter
from tts_audiobook_tool.speaker_assign.utterance_util import UtteranceUtil
from tts_audiobook_tool.web_backend import BookSession
from tts_audiobook_tool.web_models import ModelRunError
from tts_audiobook_tool.web_render import RenderVoice


@pytest.fixture(autouse=True)
def isolate_studio_settings(tmp_path, monkeypatch):
    """Keep studio preferences and saved service keys in a disposable home."""
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(home / "AppData" / "Local"))


class VoiceApp:
    """Send configured browser events through Gradio's real preprocessing and output handling."""

    def __init__(self):
        self.app = gradio_app.build_app()
        self.app.has_launched = True
        self.state = SessionState(self.app)
        self.values = {component["id"]: component["props"].get("value") for component in self.app.config["components"]}

    def event(self, name, target=None):
        return next(
            fn for fn in self.app.fns.values()
            if fn.name == name
            and (
                target is None
                or any(getattr(self.app.blocks[block], "label", None) == target for block, _ in fn.targets)
            )
        )

    async def run(self, fn, *values):
        inputs = list(values) if values else [self.values[component._id] for component in fn.inputs]
        request = gr.Request(session_hash="test-voice-workflow")
        result = await self.app.process_api(fn, inputs, self.state, request=request)
        frames = []
        while True:
            if result["is_generating"] or result["iterator"] is not None or not frames:
                frames.append(result["data"])
                for component, value in zip(fn.outputs, result["data"], strict=True):
                    if component.stateful:
                        continue
                    if isinstance(value, dict) and value.get("__type__") == "update":
                        if "value" not in value:
                            continue
                        value = value["value"]
                    self.values[component._id] = value
            if not result["is_generating"]:
                return frames
            result = await self.app.process_api(fn, inputs, self.state, request=request, iterator=result["iterator"])


def test_book_document_upload_restores_project_and_draft_with_separate_paste_mode(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    document = uploads / "Manuscript.txt"
    document.write_text("Ada waited by the empty pier.", encoding="utf-8")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(uploads))
    token = "d" * 32

    async def restore(ui):
        event = ui.event("restore_browser_session")
        ui.values[event.inputs[0]._id] = token
        await ui.run(event)

    async def exercise():
        ui = VoiceApp()
        await restore(ui)
        load = ui.event("load_book")
        book, project, mode, upload, pasted = load.inputs[:5]
        assert [component for component in load.inputs if isinstance(component, gr.File)] == [upload]
        assert ".epub" in upload.file_types and ".txt" in upload.file_types
        assert ui.values[mode._id] == "document"
        ui.values[upload._id] = {"path": str(document), "meta": {"_type": "gradio.FileData"}}
        await ui.run(load)
        session = ui.state[book._id]
        assert session.book.text_source_kind == "plain_text"
        assert session.book.phrase_groups[0].text.strip() == "Ada waited by the empty pier."
        save = ui.event("save_named_project")
        ui.values[save.inputs[0]._id] = "Saved manuscript"
        await ui.run(save)
        project_id = ui.state[project._id]
        saved = web_projects.load_project(project_id)
        try:
            assert saved.source_epub is None
            assert Path(saved.source_document).read_bytes() == document.read_bytes()
        finally:
            gradio_app.close_book_session(saved.session)
        await ui.run(ui.event("open_project_snapshot"), project_id, None)
        assert ui.values[mode._id] == "document"
        assert Path(ui.values[upload._id]["path"]).read_bytes() == document.read_bytes()
        await ui.run(ui.event("autosave_browser_session"))

        reopened = VoiceApp()
        await restore(reopened)
        load = reopened.event("load_book")
        book, project, mode, upload, pasted = load.inputs[:5]
        assert reopened.state[project._id] == project_id
        assert reopened.values[mode._id] == "document"
        assert Path(reopened.values[upload._id]["path"]).read_bytes() == document.read_bytes()

        reopened.values[mode._id] = "manual"
        reopened.values[pasted._id] = "A separate pasted manuscript."
        await reopened.run(load)
        assert reopened.state[project._id] is None
        assert reopened.values[upload._id] is None
        assert reopened.state[load.inputs[-2]._id] is None
        assert reopened.state[book._id].book.phrase_groups[0].text.strip() == "A separate pasted manuscript."

    asyncio.run(exercise())


def test_series_scope_filters_choices_and_applies_matching_cast_through_gradio(tmp_path, monkeypatch):
    series_root, voice_root = tmp_path / "series", tmp_path / "voices"
    narrator = web_voices.create_voice(RenderVoice(name="Saga narration"), root=voice_root)
    actor = web_voices.create_voice(RenderVoice(name="Saga actor"), root=voice_root)
    other = web_voices.create_voice(RenderVoice(name="Other narrator"), root=voice_root)
    web_series_cast.save_series_roles(
        "Saga",
        [
            web_series_cast.SeriesRoleAssignment("Narrator", narrator.voice_id, narrator=True),
            web_series_cast.SeriesRoleAssignment("Alex", actor.voice_id, ("Captain Alex",)),
        ],
        root=series_root, voice_root=voice_root,
    )
    monkeypatch.setattr(gradio_app, "list_series", partial(web_series_cast.list_series, root=series_root))
    monkeypatch.setattr(
        gradio_app, "apply_series_cast", partial(web_series_cast.apply_series_cast, root=series_root, voice_root=voice_root),
    )
    scoped_labels = partial(web_series_cast.scoped_voice_labels, root=series_root)
    monkeypatch.setattr(web_voice_panel, "scoped_voice_labels", scoped_labels)
    monkeypatch.setattr(web_line_voice_panel, "scoped_voice_labels", scoped_labels)
    monkeypatch.setattr(web_voice_panel, "list_voices", partial(web_voices.list_voices, root=voice_root))
    monkeypatch.setattr(web_line_voice_panel, "list_voices", partial(web_voices.list_voices, root=voice_root))
    monkeypatch.setattr(web_voice_panel, "load_voice", partial(web_voices.load_voice, root=voice_root))
    ui = VoiceApp()

    async def exercise():
        await ui.run(ui.event("refresh_series_choices"))
        refresh = ui.event("refresh_library")
        series = refresh.inputs[2]._id
        (library,) = await ui.run(refresh)
        assert {value for _, value in library[0]["choices"]} == {other.voice_id}
        ui.values[series] = web_series_cast.ALL_VOICE_SCOPE
        (unfiltered,) = await ui.run(refresh)
        assert dict(unfiltered[0]["choices"]) == {
            voice.name: voice.voice_id for voice in (actor, narrator, other)
        }
        select = ui.event("select_voice")
        narrator_selector = select.inputs[0]._id
        ui.values[narrator_selector] = other.voice_id
        await ui.run(select)
        ui.values[series] = dict(web_series_cast.voice_scope_choices(["Saga"]))["Saga"]
        (scoped,) = await ui.run(refresh)
        assert scoped[0]["value"] == other.voice_id
        expected = {
            "Narrator — Saga narration": narrator.voice_id,
            "Alex [Captain Alex] — Saga actor": actor.voice_id,
        }
        assert dict(scoped[-2]["choices"]) == expected
        (line_scoped,) = await ui.run(ui.event("refresh_voices"))
        assert dict(line_scoped[0]["choices"]) == expected

        apply = ui.event("apply_saved_series_cast")
        ui.state[apply.inputs[1]._id] = BookSession(
            Book([]), str(tmp_path), roster=Roster((RosterCharacter("ALEX", "Captain Alex"),)),
        )
        (applied,) = await ui.run(apply)
        assert "Kept existing assignments for Narrator." in applied[1]["value"]
        assert ui.state[apply.outputs[0]._id]["ALEX"].name == actor.name
        assert ui.values[narrator_selector] == other.voice_id

        ui.values[narrator_selector] = None
        await ui.run(select)
        await ui.run(apply)
        assert ui.values[narrator_selector] == narrator.voice_id

    asyncio.run(exercise())


def _uploaded_audio(directory):
    directory.mkdir()
    path = directory / "reference.wav"
    with wave.open(str(path), "wb") as clip:
        clip.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        clip.writeframes(b"\x00\x00" * 8_000)
    return {"path": str(path), "meta": {"_type": "gradio.FileData"}}


def test_completed_text_sample_comparison_exposes_all_playable_downloads(tmp_path, monkeypatch):
    labels = ["Breeze TTS 2", "Qwen3-TTS", "OmniVoice"]
    models = ["venv-breeze", "venv-qwen3tts", "venv-omnivoice"]
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: list(zip(labels, models, strict=True)))
    cache = tmp_path / "cache"
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(cache))
    audio = Path(_uploaded_audio(tmp_path / "audio")["path"]).read_bytes()
    samples = {model: tmp_path / f"{model}.wav" for model in models}
    for sample in samples.values():
        sample.write_bytes(audio)

    def render_sample(model, text, _voice, *, cancel_event, **_kwargs):
        if model == models[1]:
            if text == "Stop this comparison.":
                cancel_event.set()
            raise ModelRunError("Sample synthesis failed.")
        return str(samples[model])

    monkeypatch.setattr(gradio_app, "render_model_sample", render_sample)
    ui = VoiceApp()
    compare = ui.event("compare_samples")
    request = gr.Request(session_hash="test-text-sample-comparison")

    async def run_samples(selected, text):
        inputs = [selected, text, *[ui.values[component._id] for component in compare.inputs[2:]]]
        result = await ui.app.process_api(
            compare, inputs, ui.state, request=request, session_hash=request.session_hash,
        )
        first = result["data"]
        while result["is_generating"]:
            result = await ui.app.process_api(
                compare, [], ui.state, request=request, session_hash=request.session_hash,
                iterator=result["iterator"],
            )
        return first, result["data"]

    def assert_playable(player, index):
        assert player["label"] == labels[index] and player["visible"]
        assert player["value"]["orig_name"] == samples[models[index]].name
        cached = Path(player["value"]["path"])
        assert cached.is_relative_to(cache)
        assert cached.read_bytes() == audio

    async def exercise():
        assert all(isinstance(player, gr.Audio) and player.buttons == ["download"] for player in compare.outputs[2:])
        _, (status, stop, *players) = await run_samples(models, "A comparison.")
        assert "Sample synthesis failed." in status["value"]
        assert stop["interactive"] is False
        assert_playable(players[0], 0)
        assert_playable(players[2], 2)
        assert players[1]["value"] is None and players[1]["visible"] is False

        _, (_, *unchanged) = await run_samples(models, " ")
        assert unchanged == [gr.skip()] * len(unchanged)

        (_, active_stop, *cleared), (status, stop, *players) = await run_samples(models, "Stop this comparison.")
        assert active_stop["interactive"]
        assert all(player["value"] is None and player["visible"] is False for player in cleared)
        assert "Generation stopped." in status["value"]
        assert stop["interactive"] is False
        assert_playable(players[0], 0)
        assert all(player["value"] is None and player["visible"] is False for player in players[1:])

    asyncio.run(exercise())


def test_completed_audiobook_exposes_download_until_another_book_is_imported(tmp_path, monkeypatch):
    export = tmp_path / "audiobook.abr.m4b"
    export.write_bytes(b"M4B export fixture")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [("Breeze TTS 2", "venv-breeze")])
    monkeypatch.setattr(gradio_app, "render_model_book", lambda *_args, **_kwargs: str(export))
    ui = VoiceApp()

    async def exercise():
        generate = ui.event("generate_audiobook")
        import_book = ui.event("load_book")
        ui.values[import_book.inputs[2]._id] = "manual"
        input_text = import_book.inputs[4]._id
        ui.values[input_text] = "First audiobook."
        await ui.run(import_book)

        button = generate.outputs[1]
        assert isinstance(button, gr.DownloadButton)
        assert button.interactive and not button.visible
        _, (_, download, _) = await ui.run(generate)
        assert download["visible"]
        assert download["value"]["orig_name"] == export.name
        assert Path(download["value"]["path"]).read_bytes() == export.read_bytes()

        ui.values[input_text] = "Another audiobook."
        (imported,) = await ui.run(import_book)
        cleared = imported[import_book.outputs.index(button)]
        assert cleared["visible"] is False and cleared["value"] is None

    asyncio.run(exercise())


def test_activity_recovers_audiobook_download_when_the_final_response_is_missed(tmp_path, monkeypatch):
    export = tmp_path / "audiobook.abr.m4b"
    export.write_bytes(b"M4B export fixture")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [("Breeze TTS 2", "venv-breeze")])
    monkeypatch.setattr(gradio_app, "render_model_book", lambda *_args, **_kwargs: str(export))
    ui = VoiceApp()
    generate = ui.event("generate_audiobook")
    refresh = ui.event("refresh_activity")
    status, button, stop = generate.outputs
    request = gr.Request(session_hash="test-voice-workflow")
    book = Book([BookSection([PhraseGroup([Phrase("One line.", Reason.SENTENCE)])])])
    book_id = generate.inputs[0]._id
    session = BookSession(book, str(tmp_path))
    ui.state[book_id] = session

    async def exercise():
        values = [ui.values[component._id] for component in generate.inputs]
        running = await ui.app.process_api(generate, values, ui.state, request=request)
        assert running["data"][-1]["interactive"] is True
        # Complete the render without applying its last queue response to the browser.
        await ui.app.process_api(generate, [], ui.state, request=request, iterator=running["iterator"])
        assert ui.values[button._id] is None
        original_hash = gr.processing_utils.hash_file

        def avoid_rehash(path, *args, **kwargs):
            assert Path(path).name != export.name, "Activity refresh hashed the audiobook again"
            return original_hash(path, *args, **kwargs)

        monkeypatch.setattr(gr.processing_utils, "hash_file", avoid_rehash)
        ui.state[book_id] = None
        (loading,) = await ui.run(refresh)
        assert loading[refresh.outputs.index(button)] == gr.skip()
        ui.state[book_id] = session
        (activity,) = await ui.run(refresh)
        assert "Audiobook ready." in activity[1]["value"]
        assert activity[refresh.outputs.index(status)]["value"] == "Audiobook ready."
        assert activity[refresh.outputs.index(stop)]["interactive"] is False
        download = activity[refresh.outputs.index(button)]
        assert download["visible"]
        assert download["value"]["orig_name"] == export.name
        assert Path(download["value"]["path"]).read_bytes() == export.read_bytes()
        (unchanged,) = await ui.run(refresh)
        assert unchanged[refresh.outputs.index(button)] == gr.skip()

    asyncio.run(exercise())


def test_live_console_and_overall_audio_speed_update_before_render_finishes(tmp_path, monkeypatch):
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [("Breeze TTS 2", "venv-breeze")])
    halfway = Event()
    finish = Event()

    def render(_model, _session, _voices, *, on_console, on_telemetry, **_kwargs):
        on_console("Saved audio for the first batch.\n")
        on_telemetry(BookRenderTelemetry(processed=2, total=4, speed_multiplier=10.0))
        halfway.set()
        assert finish.wait(10)
        on_telemetry(BookRenderTelemetry(processed=4, total=4, speed_multiplier=8.0))

    monkeypatch.setattr(gradio_app, "render_model_book", render)
    ui = VoiceApp()
    generate = ui.event("generate_audiobook")
    refresh = ui.event("refresh_activity")
    assert refresh.queue is False
    workspace = next(
        node for node in ui.app.config["layout"]["children"]
        if getattr(ui.app.blocks[node["id"]], "elem_id", None) == "studio-workspace"
    )
    tabs, console_form, *_ = workspace["children"]
    console = refresh.outputs[0]
    assert isinstance(ui.app.blocks[tabs["id"]], gr.Tabs)
    assert console._id in {node["id"] for node in console_form["children"]}
    assert console.visible and console.label and console.placeholder
    book = Book([BookSection([PhraseGroup([Phrase(f"Line {i}.", Reason.SENTENCE)]) for i in range(4)])])
    ui.state[generate.inputs[0]._id] = BookSession(book, str(tmp_path))

    async def exercise():
        job = asyncio.create_task(ui.run(generate))
        try:
            assert await asyncio.to_thread(halfway.wait, 10)
            (midway,) = await ui.run(refresh)
            assert "Saved audio for the first batch." in midway[0]
            assert "2 of 4 segments · 50%" in midway[1]["value"]
            assert "10.0x" in midway[1]["value"]
            assert '<progress aria-label="Overall audiobook progress" max="4" value="2">' in midway[1]["value"]

            viewer = gr.Request(session_hash="another-session")
            other = await ui.app.process_api(refresh, [None, None], SessionState(ui.app), request=viewer)
            assert all("value" not in item for item in other["data"][:2])
        finally:
            finish.set()
            await job
        (completed,) = await ui.run(refresh)
        assert "Selected lines are ready" in completed[0]
        assert "4 of 4 segments · 100%" in completed[1]["value"]
        assert "8.0x" in completed[1]["value"]

    asyncio.run(exercise())


@pytest.mark.parametrize("fail", [False, True], ids=["success", "failure"])
def test_local_qwen_activity_is_visible_during_analysis_and_hidden_afterward(tmp_path, monkeypatch, fail):
    from tts_audiobook_tool import web_activity_panel

    now = 100
    monkeypatch.setattr(web_activity_panel, "monotonic", lambda: now)
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [("Breeze TTS 2", "venv-breeze")])
    streaming = Event()
    finish = Event()
    reading = "Qwen is reading the prompt · 2,515 input tokens processed"
    writing = "Qwen is writing tags · 18 speaker labels drafted · 982 characters · 3s"
    notice = "The model disconnected." if fail else "3 of 3 dialogue chunks complete."

    def local_qwen(_log, *, thinking, on_activity):
        assert thinking == ("off" if fail else "medium")
        return nullcontext(on_activity)

    def analyze_dialogue(session, _key, _model, *, on_progress, on_work_progress, local_tagger, **_kwargs):
        nonlocal now
        assert _kwargs["request_concurrency"] == 1
        on_work_progress(0, 80)
        on_progress(0, 3, "Starting dialogue analysis")
        now += 10
        on_work_progress(20, 80)
        on_progress(1, 3, "Chunk 2/3 (lines 7–12) · analyzing")
        local_tagger("Qwen is preparing the prompt…")
        local_tagger(reading)
        local_tagger("Qwen is reasoning · 2s")
        local_tagger(writing)
        streaming.set()
        assert finish.wait(10)
        if fail:
            raise gradio_app.WebBackendError(notice)
        on_progress(3, 3, "Chunk 3/3 complete")
        return replace(session, attribution_notice=notice)

    monkeypatch.setattr(gradio_app, "local_qwen", local_qwen)
    monkeypatch.setattr(gradio_app, "analyze_book_dialogue", analyze_dialogue)
    ui = VoiceApp()
    analyze = ui.event("analyze_book")
    refresh = ui.event("refresh_activity")
    book = Book([BookSection([PhraseGroup([Phrase("Hello.", Reason.SECTION_BREAK)], is_dialog=True)])])
    ui.state[analyze.inputs[0]._id] = BookSession(book, str(tmp_path))
    qwen = next(
        component for component in analyze.inputs
        if isinstance(component, gr.Checkbox) and component.label.startswith("Use local Qwen")
    )
    ui.values[qwen._id] = True
    thinking = next(component for component in analyze.inputs if getattr(component, "label", None) == "Local Qwen thinking")
    assert ui.values[thinking._id] == "medium"
    if fail:
        ui.values[thinking._id] = "off"

    async def exercise():
        (controls,) = await ui.run(ui.event("show_thinking_control"), True)
        assert [control["visible"] for control in controls] == [True, False, False]
        job = asyncio.create_task(ui.run(analyze))
        try:
            assert await asyncio.to_thread(streaming.wait, 10)
            (midway,) = await ui.run(refresh)
            assert reading in midway[0]
            assert "Qwen is reasoning" in midway[0] and writing in midway[0]
            panel = midway[2]
            assert panel["visible"] is True
            assert "Chunk 2/3 (lines 7–12)" in panel["value"]
            assert writing in panel["value"]
            assert "ETA 30s" in panel["value"]
            assert "1 of 3 chunks complete" in panel["value"]
            assert 'max="3" value="1"' in panel["value"]

            viewer = gr.Request(session_hash="another-session")
            other = await ui.app.process_api(refresh, [None, None], SessionState(ui.app), request=viewer)
            assert "value" not in other["data"][2]
        finally:
            finish.set()
            frames = await job
        assert frames[-1][-1]["value"] == notice
        (completed,) = await ui.run(refresh)
        assert completed[2]["visible"] is False

    asyncio.run(exercise())



def test_analyze_retry_keeps_book_state_and_requests_only_missing_chunks(tmp_path, monkeypatch):
    import json

    import requests

    monkeypatch.setattr(web_analysis_recovery, "recovery_root", lambda: tmp_path / "recovery")
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [])
    ui = VoiceApp()
    analyze = ui.event("analyze_book")
    state_id = analyze.inputs[0]._id
    ui.values[analyze.inputs[1]._id] = "test-key"
    for setting in analyze.inputs:
        if isinstance(setting, gr.Checkbox):
            ui.values[setting._id] = False
    sections = [
        BookSection([
            PhraseGroup([Phrase("word " * 3200, Reason.PARAGRAPH)]),
            PhraseGroup([Phrase(f"“{line}”", Reason.SECTION_BREAK)], is_dialog=True),
        ])
        for line in ("First.", "Second.")
    ]
    original = BookSession(Book(sections=sections), str(tmp_path), attribution_dir=str(tmp_path))
    requested = []

    def post(_http, _url, **kwargs):
        prompt = kwargs["json"]["messages"][1]["content"]
        requested.append("first" if "Current passage, starting at line 1:" in prompt else "second")
        if len(requested) in (1, 3):
            raise requests.Timeout()
        response = requests.Response()
        response.status_code = 200
        reply = {"characters": [], "speakers": {"1": "UNKNOWN"}, "uncertain": []}
        response._content = json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode()
        return response

    monkeypatch.setattr(requests.Session, "post", post)

    async def exercise():
        (empty,) = await ui.run(analyze)
        assert "saved project" in empty[-1]["value"] and "segmentation settings" in empty[-1]["value"]
        assert requested == []

        ui.state[state_id] = original
        failed = await ui.run(analyze)
        assert "timed out" in failed[-1][-1]["value"]
        assert ui.state[state_id] is original

        partial = await ui.run(analyze)
        assert "1 of 2 dialogue chunks complete" in partial[-1][-1]["value"]
        assert len(ui.state[state_id].attributions.ranges) == 1

        complete = await ui.run(analyze)
        assert "2 of 2 dialogue chunks complete" in complete[-1][-1]["value"]
        assert len(ui.state[state_id].attributions.ranges) == 2
        assert requested == ["first", "first", "second", "second"]

    asyncio.run(exercise())


def test_voice_library_is_the_next_top_level_tab_after_series_builder():
    app = gradio_app.build_app()

    def descendants(node):
        for child in node.get("children", []):
            yield child["id"]
            yield from descendants(child)

    workspace = next(
        node for node in app.config["layout"]["children"]
        if getattr(app.blocks[node["id"]], "elem_id", None) == "studio-workspace"
    )
    tabs = workspace["children"][0]
    assert isinstance(app.blocks[tabs["id"]], gr.Tabs)
    tabs_by_label = [(app.blocks[node["id"]].label, node) for node in tabs["children"]]
    labels = [label for label, _ in tabs_by_label]
    library_index = labels.index("Series Builder") + 1
    assert labels[library_index] == "Voice Library"
    assert labels.count("Voice Library") == 1
    assert {"Voice Chat", "Tools"}.isdisjoint(labels)

    reference, = (
        block for block in app.blocks.values() if isinstance(block, gr.Audio) and block.label == "Reference audio"
    )
    assert reference._id in set(descendants(tabs_by_label[library_index][1]))


def test_reference_upload_and_recording_transcribe_with_editable_fallback(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    reference = _uploaded_audio(upload_dir)
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(upload_dir))
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [])
    calls = []
    trim_calls = []

    def transcribe(path, *, language_code, trim_start, trim_end):
        calls.append((Path(path).read_bytes(), language_code, trim_start, trim_end))
        if language_code == "de":
            raise ModelRunError("Recognizer unavailable.")
        return "Recognized sample."

    monkeypatch.setattr(web_voice_panel, "transcribe_model_reference", transcribe)

    def preview(path, *, trim_start, trim_end):
        trim_calls.append((trim_start, trim_end))
        result = tmp_path / "trimmed.wav"
        result.write_bytes(Path(path).read_bytes())
        return str(result)

    monkeypatch.setattr(web_voice_panel, "preview_model_reference", preview)
    ui = VoiceApp()

    async def exercise():
        narrator = ui.event("transcribe_new", "Reference audio")
        character = ui.event("transcribe_new", "Character reference audio")
        assert {kind for _, kind in narrator.targets} == {"upload", "stop_recording"}
        assert {kind for _, kind in character.targets} == {"upload", "stop_recording"}

        start, done = await ui.run(narrator, reference, "en")
        assert start[0] == gr.update(value="", interactive=False)
        assert done[0] == gr.update(value="Recognized sample.", interactive=True)
        assert done[1]["visible"] is False

        start, done = await ui.run(character, reference, "de")
        assert start[0] == gr.update(value="", interactive=False)
        assert done[0] == gr.update(interactive=True)
        assert done[1]["visible"] is True

        retry = ui.event("result")
        (done,) = await ui.run(retry, reference, "en", 0.1, 0.5)
        assert done[0]["value"] == "Recognized sample."
        ui.values[retry.outputs[0]._id] = "Manually edited transcript."
        await ui.run(retry, reference, "de", 0.1, 0.5)
        assert ui.values[retry.outputs[0]._id] == "Manually edited transcript."

        (done,) = await ui.run(ui.event("preview_trim"), reference, 0.1, 0.5)
        assert done[0]["visible"] is True
        assert Path(done[0]["value"]["path"]).is_file()
        assert not (tmp_path / "trimmed.wav").exists()

    asyncio.run(exercise())
    assert calls == [
        (Path(reference["path"]).read_bytes(), "en", 0, None),
        (Path(reference["path"]).read_bytes(), "de", 0, None),
        (Path(reference["path"]).read_bytes(), "en", 0.1, 0.5),
        (Path(reference["path"]).read_bytes(), "de", 0.1, 0.5),
    ]
    assert trim_calls == [(0.1, 0.5)]


def test_library_selection_reaches_samples_cast_and_saved_project(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    reference = _uploaded_audio(upload_dir)
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(upload_dir))
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [("Breeze TTS 2", "venv-breeze")])
    voice_root = tmp_path / "voices"
    project_root = tmp_path / "projects"
    monkeypatch.setattr(web_voice_panel, "list_voices", partial(web_voices.list_voices, root=voice_root))
    monkeypatch.setattr(web_voice_panel, "load_voice", partial(web_voices.load_voice, root=voice_root))
    monkeypatch.setattr(gradio_app, "load_voice", partial(web_voices.load_voice, root=voice_root))
    monkeypatch.setattr(gradio_app, "matching_voice_id", partial(web_voices.matching_voice_id, root=voice_root))
    for method in ("create_project", "list_projects", "load_project"):
        monkeypatch.setattr(gradio_app, method, partial(getattr(web_projects, method), root=project_root))

    narrator = RenderVoice(
        reference["path"], "Edited reference.", name="Library narrator", trim_start=0.1, trim_end=0.8,
        pan=-0.45, volume=85, room_reverb=RoomReverb.SMALL_DRR22.id,
        model_instructions=(("breeze_tts_2_local", "Read gently."), ("future_model", "Keep this instruction.")),
        presets=(("qwen3tts_local", "vivian"), ("pocket_local", "alba"), ("future_model", "future-speech")),
        max_reference_silence=0.4,
    )
    actor = replace(narrator, name="Rue voice", pan=0.4)
    saved_narrator = web_voices.create_voice(narrator, root=voice_root, upload_root=upload_dir)
    saved_actor = web_voices.create_voice(actor, root=voice_root, upload_root=upload_dir)
    book = Book([BookSection([
        PhraseGroup([Phrase("Hello, Aya.", Reason.PARAGRAPH)], is_dialog=True),
        PhraseGroup([Phrase("Time to go.", Reason.PARAGRAPH)], is_dialog=True),
        PhraseGroup([Phrase("I'll be right there.", Reason.SECTION_BREAK)], is_dialog=True),
    ])])
    session = BookSession(book, str(tmp_path))
    rue_direction = "Slightly more measured pace."
    mina_legacy_direction = "Low, gravelly voice with a stern, theatrical cadence."
    roster = Roster((
        RosterCharacter("AYA", "Aya", is_narrator=True, voice_direction=NEUTRAL_CHARACTER_VOICE_DIRECTION),
        RosterCharacter("RUE", "Rue", aliases=("Ruby", "Lady Rue"), voice_direction=rue_direction),
        RosterCharacter("MINA", "Mina", gender="female", voice_direction=mina_legacy_direction),
    ))
    unidentified_female = "OTHER:unidentified female"
    unidentified_male = "OTHER:unidentified male"
    epub = upload_dir / "book.epub"
    epub.write_bytes(b"test EPUB")
    monkeypatch.setattr(gradio_app.TextImportPanel, "import_book", staticmethod(lambda *_: session))
    rendered = []
    analysis_requests = []
    rendered_books = []
    played_books = []
    chunk_sent = Event()
    finish_analysis = Event()

    def analyze_dialogue(session, _key, _model, *, on_log, **_kwargs):
        assert _kwargs["performance_cues"] is True
        assert _kwargs["character_voices"] is True
        assert _kwargs["request_concurrency"] == 20
        if session.attributions.ranges:
            on_log("Reusing saved dialogue labels.")
            return session
        analysis_requests.append(session)
        on_log("Sending chapter 1 for analysis.")
        chunk_sent.set()
        assert finish_analysis.wait(10)
        assigned_range = RangeAttribution(0, 3, UtteranceUtil.range_text_hash(book, 0, 3), (
            UtteranceAttribution((0,), "RUE", delivery=DeliveryCue("Hushed", "gasps")),
            UtteranceAttribution((1,), "MINA"),
            UtteranceAttribution((2,), unidentified_female),
        ))
        on_log("Chapter 1 complete.")
        on_log("Book analysis complete.")
        return replace(
            session, roster=roster, attributions=AttributionsFile((assigned_range,)),
            attribution_notice="Book analysis complete.",
        )

    def render_sample(model, text, voice, **kwargs):
        rendered.append(voice)
        return reference["path"]

    def render_book(model, session, voices, **kwargs):
        rendered_books.append((voices, kwargs["performance_cues"], kwargs["character_voices"]))

    def play_book(model, session, voices, **kwargs):
        played_books.append((voices, kwargs["performance_cues"], kwargs["character_voices"]))
        return (chunk for chunk in ())

    monkeypatch.setattr(gradio_app, "analyze_book_dialogue", analyze_dialogue)
    monkeypatch.setattr(gradio_app, "render_model_sample", render_sample)
    monkeypatch.setattr(gradio_app, "render_model_book", render_book)
    monkeypatch.setattr(web_playback_panel, "play_book", play_book)
    monkeypatch.setattr(
        web_voice_panel, "transcribe_model_reference", lambda *_args, **_kw: pytest.fail("New media is required."),
    )
    ui = VoiceApp()

    async def exercise():
        await ui.run(ui.event("refresh_library"))
        select = ui.event("select_voice")
        ui.values[select.inputs[0]._id] = saved_actor.voice_id
        await ui.run(select)
        compare = ui.event("compare_samples")
        await ui.run(compare, ["venv-breeze"], "A preview.", "en", *[ui.values[c._id] for c in compare.inputs[3:]])
        assert rendered == [replace(actor, reference_path=rendered[0].reference_path)]

        load = ui.event("load_book")
        fields = [ui.values[component._id] for component in load.inputs]
        fields[3] = {"path": str(epub), "meta": {"_type": "gradio.FileData"}}
        (loaded,) = await ui.run(load, *fields)
        assert loaded[4]["choices"] == [["Narrator", "NARRATOR"]]
        analyze = ui.event("analyze_book")
        character_control = analyze.inputs[-2]
        assert ui.values[character_control._id] is False
        ui.values[character_control._id] = True
        ui.values[analyze.inputs[1]._id] = "fixture-key"
        analysis_control = analyze.inputs[-1]
        assert ui.values[analysis_control._id] is True
        job = asyncio.create_task(ui.run(analyze))
        try:
            assert await asyncio.to_thread(chunk_sent.wait, 10)
            (live_log,) = await ui.run(ui.event("refresh_activity"))
            assert "Sending chapter 1 for analysis." in live_log[0]
            assert "Chapter 1 complete." not in live_log[0]
        finally:
            finish_analysis.set()
            _, analyzed = await job
        assert analyze.outputs[1].wrap
        assert analyze.outputs[2].filterable
        assert analyzed[1]["value"]["data"] == [["Aya", ""], ["Rue [Ruby, Lady Rue]", rue_direction], ["Mina", ""]]
        assert analyzed[2]["choices"] == [
            ["Narrator", "AYA"], ["Rue [Ruby, Lady Rue]", "RUE"], ["Mina", "MINA"],
            ["Default female voice", unidentified_female], ["Default male voice", unidentified_male],
        ]
        assert analyzed[3]["value"] == "Book analysis complete."
        (log,) = await ui.run(ui.event("refresh_activity"))
        assert "Chapter 1 complete." in log[0]
        assert log[0].count("Book analysis complete.") == 1
        assert "fixture-key" not in log[0]

        review = next(fn for fn in ui.app.fns.values() if fn.name == "update_review_sections" and len(fn.inputs) == 2)
        (sections,) = await ui.run(review)
        assert sections[0]["visible"] is True
        ui.values[review.outputs[1]._id] = sections[1]["choices"][0][1]
        (tagged_lines,) = await ui.run(ui.event("display_review_section"))
        assert [row[2] for row in tagged_lines[0]["value"]["data"]] == ["Rue", "Mina", "Unidentified female"]
        assert ["Rue [Ruby, Lady Rue]", "RUE"] in tagged_lines[2]["choices"]
        reviewed_cue = tagged_lines[0]["value"]["data"][0][4]
        assert "Hushed" in reviewed_cue and "gasps" in reviewed_cue
        assert [row[5] for row in tagged_lines[0]["value"]["data"]] == [rue_direction, "", ""]

        show_cast = ui.event("show_cast_voice")
        save_assignment = ui.event("save_cast_assignment")
        generate = ui.event("generate_audiobook")
        cast_state = save_assignment.inputs[1]._id
        cast_role = show_cast.inputs[0]._id
        voice_picker = next(component for component in save_assignment.inputs if getattr(component, "label", None) == "Choose a saved voice")
        cast_status = next(component for component in save_assignment.outputs if getattr(component, "label", None) == "Casting status")
        assert all((voice_picker._id, "input") not in fn.targets for fn in ui.app.fns.values())

        async def pick_role(role):
            ui.values[cast_role] = role
            await ui.run(show_cast)

        await pick_role(analyzed[2]["choices"][1][1])
        assert "narrator voice with subtle character direction" in ui.values[cast_status._id]
        ui.values[voice_picker._id] = saved_actor.voice_id
        assert ui.state[cast_state] == {}
        await ui.run(save_assignment)
        assert ui.state[cast_state]["RUE"].name == actor.name
        assert ui.values[cast_status._id] == "Saved Rue voice for Rue."

        await pick_role("MINA")
        assert "narrator voice with subtle character direction" in ui.values[cast_status._id]
        assert "MINA" not in ui.state[cast_state]
        await pick_role(unidentified_male)
        assert "Default male voice is unassigned" in ui.values[cast_status._id]
        await pick_role(unidentified_female)
        assert "Default female voice is unassigned" in ui.values[cast_status._id]
        ui.values[voice_picker._id] = saved_actor.voice_id
        await ui.run(save_assignment)
        assert ui.values[cast_status._id] == "Saved Rue voice for Default female voice."
        assert ui.state[cast_state][unidentified_female].name == actor.name
        await pick_role("MINA")
        assert ui.values[cast_status._id] == "Mina uses the default female voice."
        assert "MINA" not in ui.state[cast_state]
        await pick_role("RUE")
        assert ui.values[cast_status._id] == "Rue uses Rue voice."
        assert ui.values[voice_picker._id] == saved_actor.voice_id

        await pick_role("AYA")
        ui.values[voice_picker._id] = saved_narrator.voice_id
        assert ui.values[select.inputs[0]._id] == saved_actor.voice_id
        await ui.run(save_assignment)
        assert ui.values[cast_status._id] == "Saved Library narrator for the narrator."
        assert ui.values[select.inputs[0]._id] == saved_narrator.voice_id
        saved_cast = dict(ui.state[cast_state])
        await ui.run(generate)
        assert len(analysis_requests) == len(rendered_books) == 1
        rendered_cast, use_cues, use_character_voices = rendered_books[0]
        assert (use_cues, use_character_voices) == (True, True)
        assert rendered_cast == {
            "NARRATOR": replace(narrator, reference_path=rendered_cast["NARRATOR"].reference_path),
            "RUE": saved_cast["RUE"], unidentified_female: saved_cast[unidentified_female],
        }
        cue_control = next(
            component for component in generate.inputs
            if getattr(component, "label", None) == "Use saved Breeze performance cues"
        )
        ui.values[cue_control._id] = False
        await ui.run(generate)
        assert rendered_books[-1] == (rendered_cast, False, True)
        ui.values[cue_control._id] = True
        ui.values[character_control._id] = False
        await ui.run(generate)
        assert rendered_books[-1] == (rendered_cast, True, False)
        ui.values[character_control._id] = True
        await ui.run(ui.event("start"))
        assert played_books == [(rendered_cast, True, True)]
        assert len(analysis_requests) == 1
        await ui.run(analyze)
        assert len(analysis_requests) == 1
        assert ui.state[cast_state] == saved_cast
        assert ui.values[cast_role] == "AYA"
        assert ui.values[voice_picker._id] == saved_narrator.voice_id
        await ui.run(compare, ["venv-breeze"], "A narrator preview.", "en", *[ui.values[c._id] for c in compare.inputs[3:]])
        assert rendered[-1] == replace(narrator, reference_path=rendered[-1].reference_path)

        save = ui.event("save_named_project")
        values = [ui.values[component._id] for component in save.inputs]
        values[0] = "Voice workflow"
        (result,) = await ui.run(save, *values)
        assert result[-1]["value"] == "Saved Voice workflow."
        project = web_projects.list_projects(root=project_root)[0]
        open_project = ui.event("open_project_snapshot")
        ui.values[cue_control._id] = False
        ui.values[character_control._id] = False
        ui.values[analysis_control._id] = False
        (reopened,) = await ui.run(open_project, project.project_id, None)
        assert len(reopened) == len(open_project.outputs)
        assert ui.values[cue_control._id] is True
        assert ui.values[character_control._id] is True
        assert ui.values[analysis_control._id] is True
        project_actor = ui.state[cast_state]["RUE"]
        assert project_actor.reference_path != saved_cast["RUE"].reference_path
        for role in ("RUE", unidentified_female):
            await pick_role(role)
            assert ui.values[voice_picker._id] == saved_actor.voice_id

        web_voices.save_voice(
            saved_actor.voice_id, replace(actor, transcript="Edited in the library only."),
            root=voice_root, upload_root=upload_dir,
        )
        await pick_role("RUE")
        assert ui.values[voice_picker._id] is None
        assert ui.values[cast_status._id] == "Rue uses a saved copy of Rue voice."
        assert ui.state[cast_state]["RUE"] == project_actor

        web_voices.delete_voice(saved_actor.voice_id, root=voice_root)
        await ui.run(open_project, project.project_id, None)
        await pick_role("RUE")
        assert ui.values[voice_picker._id] is None
        assert ui.values[cast_status._id] == "Rue uses a saved copy of Rue voice."
        assert ui.state[cast_state]["RUE"] == project_actor
        await ui.run(compare, ["venv-breeze"], "A second preview.", "en", *[ui.values[c._id] for c in compare.inputs[3:]])
        assert len(rendered) == 3
        assert rendered[-1] == replace(narrator, reference_path=rendered[-1].reference_path)

        opened = web_projects.load_project(project.project_id, root=project_root)
        try:
            assert opened.performance_cues is True
            assert opened.character_voices is True
            assert opened.analyze_performance_cues is True
            assert opened.session.roster.get("RUE").voice_direction == rue_direction
            assert opened.session.roster.get("MINA").voice_direction == mina_legacy_direction
            assert opened.session.attributions.by_first_line(opened.session.book)[0].delivery == DeliveryCue("Hushed", "gasps")
            assert opened.narrator == replace(narrator, reference_path=opened.narrator.reference_path)
            assert opened.voices["RUE"] == replace(actor, reference_path=opened.voices["RUE"].reference_path)
            assert opened.voices[unidentified_female] == replace(actor, reference_path=opened.voices[unidentified_female].reference_path)
            assert "MINA" not in opened.voices
            assert Path(opened.voices["RUE"].reference_path).is_file()
        finally:
            gradio_app.close_book_session(opened.session)

        voice_mode = next(
            component for component in save_assignment.inputs if getattr(component, "label", None) == "Voice source"
        )
        ui.values[voice_mode._id] = "narrator"
        await ui.run(save_assignment)
        assert ui.state[cast_state]["RUE"] == RenderVoice()
        ui.values[voice_mode._id] = "auto"
        await ui.run(save_assignment)
        assert "RUE" not in ui.state[cast_state]

    asyncio.run(exercise())


def test_saved_analysis_status_returns_on_reopen_and_clears_on_import(tmp_path, monkeypatch):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "cache"))
    recovery_dir = tmp_path / "recovery"
    recovery_dir.mkdir()
    monkeypatch.setattr(web_analysis_recovery, "recovery_root", lambda: recovery_dir)
    recovery_notice = "Dialogue recovery available with 1 saved chunk range."
    monkeypatch.setattr(web_analysis_recovery, "available_notice", lambda _directory: recovery_notice)
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [("Breeze TTS 2", "venv-breeze")])
    project_root = tmp_path / "projects"
    for method in ("create_project", "list_projects", "load_project"):
        monkeypatch.setattr(gradio_app, method, partial(getattr(web_projects, method), root=project_root))
    notice = "0 of 1 dialogue chunks complete. Skipped chunk 1 (lines 1–1) after invalid replies."

    def analyze_dialogue(session, key, *_args, **_kwargs):
        return replace(session, attribution_notice=f"{notice} {key}")

    monkeypatch.setattr(gradio_app, "analyze_book_dialogue", analyze_dialogue)
    ui = VoiceApp()

    async def exercise():
        load = ui.event("load_book")
        analyze = ui.event("analyze_book")
        save = ui.event("save_named_project")
        reopen = ui.event("open_project_snapshot")
        analysis_status = analyze.outputs[-1]
        ui.values[load.inputs[2]._id] = "manual"
        ui.values[load.inputs[4]._id] = "“Hello.”"
        (imported,) = await ui.run(load)
        assert imported[load.outputs.index(analysis_status)]["value"] == recovery_notice
        ui.values[analyze.inputs[1]._id] = "fixture-key"
        await ui.run(analyze)
        ui.values[save.inputs[0]._id] = "Skipped analysis"
        await ui.run(save)
        project = web_projects.list_projects(root=project_root)[0]
        (opened,) = await ui.run(reopen, project.project_id, None)
        reopened_status = opened[reopen.outputs.index(analysis_status)]
        assert reopened_status["visible"] is True
        assert reopened_status["value"] == f"{notice} [redacted] {recovery_notice}"

        monkeypatch.setattr(web_analysis_recovery, "available_notice", lambda _directory: "")
        ui.values[load.inputs[4]._id] = "A different book."
        (imported,) = await ui.run(load)
        cleared_status = imported[load.outputs.index(analysis_status)]
        assert cleared_status["visible"] is False
        assert cleared_status["value"] is None
        gradio_app.close_book_session(ui.state[load.inputs[0]._id])

    asyncio.run(exercise())


def test_character_merge_confirms_current_pair_and_survives_reopening(tmp_path, monkeypatch):
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [("Breeze TTS 2", "venv-breeze")])
    monkeypatch.setattr(gradio_app, "analyze_book_dialogue", lambda *_args, **_kwargs: pytest.fail("Merge is local."))
    project_root = tmp_path / "projects"
    for method in ("list_projects", "load_project", "save_project"):
        monkeypatch.setattr(gradio_app, method, partial(getattr(web_projects, method), root=project_root))
    book = Book([BookSection([
        PhraseGroup([Phrase("“Hello.”", Reason.PARAGRAPH)], is_dialog=True),
        PhraseGroup([Phrase("“Welcome.”", Reason.SECTION_BREAK)], is_dialog=True),
    ])])
    roster = Roster((
        RosterCharacter("SYKORA", "Sykora", aliases=("Batty", "B-31", "Subject B-31", "Princess Sykora", "Kora")),
        RosterCharacter("SYKORRA", "Sykorra"),
        RosterCharacter("SECOND_SYKORA", "Sykora"), RosterCharacter("AYA", "Aya", is_narrator=True),
    ))
    attributed = RangeAttribution(0, 2, UtteranceUtil.range_text_hash(book, 0, 2), (
        UtteranceAttribution((0,), "SYKORRA"), UtteranceAttribution((1,), "SYKORA"),
    ))
    session = BookSession(book, str(tmp_path), roster=roster, attributions=AttributionsFile((attributed,)))
    actor = RenderVoice(name="Kept voice", instructions="Speak clearly.")
    project = web_projects.create_project(
        "Duplicate cast", session, narrator=RenderVoice(),
        voices={"SYKORA": actor, "SYKORRA": RenderVoice(name="Duplicate voice")},
        model_id="venv-breeze", root=project_root,
    )
    ui = VoiceApp()

    async def exercise():
        open_project = ui.event("open_project_snapshot")
        await ui.run(ui.event("restore_browser_session"), "0" * 32, None, None)
        await ui.run(open_project, project.project_id, None)
        refresh = ui.event("refresh_character_merge")
        (controls,) = await ui.run(refresh)
        assert "possible duplicate" in controls[0]["label"] and controls[0]["visible"]
        sykora = "Sykora [Batty, B-31, Subject B-31, Princess Sykora, Kora] (SYKORA)"
        assert [f"{sykora} / Sykorra", "SYKORA/SYKORRA"] in controls[1]["choices"]
        assert [sykora, "SYKORA"] in controls[2]["choices"]
        assert ["Sykora (SECOND_SYKORA)", "SECOND_SYKORA"] in controls[2]["choices"]
        assert all(role != "AYA" for _label, role in controls[3]["choices"])

        suggest = ui.event("select_merge_suggestion")
        ui.values[suggest.inputs[0]._id] = "SYKORA/SYKORRA"
        await ui.run(suggest)
        draft = ui.event("draft_character_merge")
        confirm = ui.event("confirm_character_merge")
        (preview,) = await ui.run(draft)
        assert preview[2]["interactive"]
        assert all(name in preview[1]["value"] for name in ("Sykora", "Sykorra", "Kept voice"))

        keep_id, remove_id = (component._id for component in confirm.inputs[2:4])
        ui.values[keep_id], ui.values[remove_id] = "SYKORRA", "SYKORA"
        (stale,) = await ui.run(confirm)
        assert "Review the current selection" in stale[-2]["value"]
        book_state, cast_state = (component._id for component in confirm.inputs[:2])
        assert ui.state[book_state].roster == roster
        assert "SYKORRA" in ui.state[cast_state]

        await ui.run(suggest)
        await ui.run(draft)
        review = next(fn for fn in ui.app.fns.values() if fn.name == "update_review_sections" and len(fn.inputs) == 1)
        (sections,) = await ui.run(review)
        ui.values[confirm.inputs[-2]._id] = sections[1]["choices"][0][1]
        ui.values[confirm.inputs[-3]._id] = "SYKORRA"
        (merged,) = await ui.run(confirm)
        assert merged[3]["value"] == "SYKORA"
        assert [row[2] for row in merged[5]["value"]["data"]] == ["Sykora", "Sykora"]
        assert ui.state[cast_state] == {"SYKORA": actor}

        (saved,) = await ui.run(ui.event("save_loaded_project"))
        assert "Saved Duplicate cast" in saved[-1]["value"]
        await ui.run(open_project, project.project_id, None)
        reopened = ui.state[book_state]
        assert reopened.roster.get("SYKORRA") is None
        assert "Sykorra" in reopened.roster.get("SYKORA").aliases
        assert reopened.attributions.speaker_of_each_line(reopened.book) == {0: "SYKORA", 1: "SYKORA"}
        assert ui.state[cast_state] == {"SYKORA": actor}
        gradio_app.close_book_session(reopened)

    asyncio.run(exercise())


def test_model_install_settings_and_batch_reach_render_callbacks(tmp_path, monkeypatch):
    if not gradio_app.model_profiles()[0].installable:
        pytest.skip("Local setup is supported on Linux")
    reference = _uploaded_audio(tmp_path / "uploads")
    installed = [("Breeze TTS 2", "venv-breeze")]
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: installed[:])
    monkeypatch.setattr("tts_audiobook_tool.web_model_panel.recommended_batch_size",
                        lambda name, **_: 5 if name == "venv-qwen3tts" else 10)
    setup = []
    setup_progress = []
    rendered = []
    bitrate = next(value for value in AAC_BITRATES if value != AAC_BITRATE_DEFAULT)

    def install(model, *, on_progress, cancel_event):
        assert not cancel_event.is_set()
        on_progress(gradio_app.ModelSetupProgress(3, 5, "Verify the environment"))
        setup.append(model)
        installed.append(("Qwen3-TTS", model))
        on_progress(gradio_app.ModelSetupProgress(5, 5, "Setup complete"))

    def render_book(model, session, voices, **kwargs):
        assert kwargs["runtime_settings"].aac_bitrate == bitrate
        rendered.append((model, kwargs["model_options"], kwargs["batch_size"]))
        return reference["path"]

    def cancel_install(*_args, **_kwargs):
        raise gradio_app.WebModelSetupError("Model setup was stopped.")

    def render_sample(model, passage, voice, **kwargs):
        rendered.append((model, kwargs["model_options"]))
        return reference["path"]

    monkeypatch.setattr(gradio_app, "install_model", install)
    monkeypatch.setattr(gr.Progress, "__call__", lambda _self, value, *, desc: setup_progress.append((value, desc)))
    monkeypatch.setattr(gradio_app, "render_model_book", render_book)
    monkeypatch.setattr(gradio_app, "render_model_sample", render_sample)
    ui = VoiceApp()

    async def exercise():
        install_event = ui.event("install_selected_model")
        assert install_event.show_progress_on == [install_event.outputs[8]]
        assert install_event.show_progress_on[0].label == "Installation status"
        sample = Book([BookSection([PhraseGroup([Phrase("Hello.", Reason.SENTENCE)])])])
        ui.state[install_event.inputs[2]._id] = BookSession(sample, str(tmp_path))

        with monkeypatch.context() as cancelled_setup:
            cancelled_setup.setattr(gradio_app, "install_model", cancel_install)
            starting, cancelled = await ui.run(install_event, "venv-qwen3tts", ["venv-breeze"], None, True, None, False)
        assert starting[-1]["interactive"] is True
        assert cancelled[-3]["value"] == "Model setup was stopped."
        assert cancelled[-2]["interactive"] is True
        assert cancelled[-1]["interactive"] is False

        _, changed = await ui.run(install_event, "venv-qwen3tts", ["venv-breeze"], None, True, None, False)
        assert changed[2]["value"] == "venv-qwen3tts"
        assert changed[3]["value"] == ["venv-breeze", "venv-qwen3tts"]
        assert changed[4] == 5
        assert changed[5]["interactive"]

        render_options = next(
            fn for fn in ui.app.fns.values()
            if fn.renderable is not None and getattr(fn.inputs[0], "label", None) == "Local speech models"
        )
        await ui.run(render_options, "venv-qwen3tts", None)
        apply = next(fn for fn in ui.state.blocks_config.fns.values() if fn.name == "apply_model_settings")
        settings = [component.value for component in apply.inputs[1:]]
        labels = [component.label for component in apply.inputs[1:]]
        settings[labels.index("Temperature")] = 0.7
        await ui.run(apply, None, *settings)
        assert ui.state[apply.inputs[0]._id] == {"venv-qwen3tts": {"temperature": 0.7}}
        generate = ui.event("generate_audiobook")
        generate_inputs = {getattr(component, "label", None): component for component in generate.inputs}
        ui.values[generate_inputs["Render on"]._id] = "local"
        ui.values[generate_inputs["Automatic M4B bitrate"]._id] = bitrate
        await ui.run(generate)
        compare = ui.event("compare_samples")
        await ui.run(compare, ["venv-breeze", "venv-qwen3tts"], "A preview.", "en",
                     *[ui.values[c._id] for c in compare.inputs[3:]])

        reset = next(fn for fn in ui.state.blocks_config.fns.values() if fn.name == "reset_model_settings")
        await ui.run(reset, None)
        assert ui.state[reset.inputs[0]._id] == {}

    asyncio.run(exercise())
    assert setup == ["venv-qwen3tts"]
    assert setup_progress[:2] == [
        ((3, 5), "Verify the environment (3/5 steps complete)"),
        ((5, 5), "Setup complete (5/5 steps complete)"),
    ]
    assert [units for units, _ in setup_progress[-2:]] == [(0, 2), (1, 2)]
    assert "ETA measuring" in setup_progress[-2][1]
    assert setup_progress[-1][1].endswith("s") and "ETA " in setup_progress[-1][1]
    assert rendered == [
        ("venv-qwen3tts", {"temperature": 0.7}, 5),
        ("venv-breeze", None),
        ("venv-qwen3tts", {"temperature": 0.7}),
    ]


def test_first_text_import_keeps_the_abr_project_selected(tmp_path, monkeypatch):
    from tts_audiobook_tool.web_abr_project import AbrProject

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    audio = uploads / "template.m4b"
    audio.write_bytes(b"ABR fixture")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(uploads))
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [("Breeze TTS 2", "venv-breeze")])
    for method in ("create_project", "list_projects", "load_project", "save_project"):
        monkeypatch.setattr(gradio_app, method, partial(getattr(web_projects, method), root=tmp_path / "projects"))
    empty = BookSession(Book([], title="Template"), str(tmp_path), project_language="fr",
                        word_substitutions={"rue": "roo"})
    template = AbrProject(empty, RenderVoice(name="Narrator"), "venv-breeze", {}, 3, "high", 4, False)
    monkeypatch.setattr(gradio_app, "read_abr_project", lambda *_: template)
    ui = VoiceApp()

    async def exercise():
        file_data = {"path": str(audio), "meta": {"_type": "gradio.FileData"}}
        await ui.run(ui.event("create_abr_project"), file_data, "New ABR project", None)
        load = ui.event("load_book")
        prior_id = ui.state[load.inputs[1]._id]
        delivery_controls = load.outputs[-3:]
        assert [ui.values[control._id] for control in delivery_controls] == [True, False, True]
        ui.values[delivery_controls[0]._id] = False
        values = [ui.values[component._id] for component in load.inputs]
        values[2] = "manual"
        values[4] = "Rue opened the door."
        await ui.run(load, *values)
        assert ui.state[load.inputs[1]._id] == prior_id
        assert ui.state[load.inputs[0]._id].language_code == "fr"
        assert ui.state[load.inputs[0]._id].word_substitutions == {"rue": "roo"}
        await ui.run(ui.event("save_loaded_project"))
        project = web_projects.load_project(prior_id, root=tmp_path / "projects")
        try:
            assert project.session.book.phrase_groups[0].text.strip() == "Rue opened the door."
            assert (project.batch_size, project.strictness, project.max_retries, project.auto_concat) == (3, "high", 4, False)
            assert project.narrator.name == "Narrator"
            assert (project.performance_cues, project.character_voices, project.analyze_performance_cues) == (
                False, False, True,
            )
        finally:
            gradio_app.close_book_session(project.session)

        ui.values[delivery_controls[0]._id] = True
        ui.values[delivery_controls[2]._id] = False
        await ui.run(ui.event("open_project_snapshot"), prior_id, None)
        assert [ui.values[control._id] for control in delivery_controls] == [False, False, True]

        values = [ui.values[component._id] for component in load.inputs]
        values[2] = "manual"
        values[4] = "Mina opened the next door."
        await ui.run(load, *values)
        assert ui.state[load.inputs[1]._id] is None
        assert [ui.values[control._id] for control in delivery_controls] == [True, False, True]

    asyncio.run(exercise())


def test_compare_resolves_remote_selection_for_the_current_endpoint(tmp_path, monkeypatch):
    from tts_audiobook_tool.web_remote_models import REMOTE_MODEL_ID

    reference = _uploaded_audio(tmp_path / "uploads")
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [])
    selected = object()
    sent = []

    def resolve(endpoint, _state):
        assert endpoint == "http://127.0.0.1:8000"
        return selected

    def render_sample(model, _text, _voice, **kwargs):
        sent.append((model, kwargs["remote_selection"]))
        return reference["path"]

    monkeypatch.setattr(gradio_app.RemoteModelPanel, "selection_for", staticmethod(resolve))
    monkeypatch.setattr(gradio_app, "render_model_sample", render_sample)
    ui = VoiceApp()
    compare = ui.event("compare_samples")
    values = [ui.values[component._id] for component in compare.inputs]
    values[0] = [REMOTE_MODEL_ID]
    values[1] = "An example."
    endpoint = next(index for index, component in enumerate(compare.inputs)
                    if getattr(component, "label", None) == "Remote server base URL")
    values[endpoint] = "http://127.0.0.1:8000"
    asyncio.run(ui.run(compare, *values))
    assert sent == [(REMOTE_MODEL_ID, selected)]


def test_browser_draft_restores_book_and_settings_without_starting_analysis(tmp_path, monkeypatch):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio"))
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [("Breeze TTS 2", "venv-breeze")])
    monkeypatch.setattr(gradio_app, "analyze_book_dialogue", lambda *a, **kw: pytest.fail("analysis on restore"))
    monkeypatch.setattr(gradio_app, "render_model_book", lambda *a, **kw: pytest.fail("render on restore"))
    token = "a" * 32

    async def connect(ui, token):
        restore = ui.event("restore_browser_session")
        ui.values[restore.inputs[0]._id] = token
        return (await ui.run(restore))[0]

    async def exercise():
        ui = VoiceApp()
        await connect(ui, token)
        load = ui.event("load_book")
        ui.values[load.inputs[2]._id] = "manual"
        ui.values[load.inputs[4]._id] = "Ada nodded. “Yes.”"
        await ui.run(load)
        analyze = ui.event("analyze_book")
        model = next(c for c in analyze.inputs if getattr(c, "label", None) == "LLM model")
        ui.values[model._id] = "saved-model"
        concurrency = next(c for c in analyze.inputs if getattr(c, "label", None) == "Concurrent remote analysis requests")
        assert ui.values[concurrency._id] == 20
        ui.values[concurrency._id] = 8
        ui.values[analyze.inputs[1]._id] = "secret-only-in-this-tab"
        await ui.run(ui.event("autosave_browser_session"))
        original = ui.state[load.inputs[0]._id]
        assert original.book.phrase_groups
        # Existing exports have no browser result state after an app restart.
        run = Path(original.project_dir) / "renders" / ("1" * 64)
        run.mkdir(parents=True)
        assert save_book_to_project_text_file(str(run / PROJECT_TEXT_FILE_NAME), original.book) == ""
        export = run / "audiobook.abr.m4b"
        export.write_bytes(b"Existing M4B for the saved book")
        newer = run.with_name("2" * 64)
        newer.mkdir()
        edited = replace(original.book, title="Another revision")
        assert save_book_to_project_text_file(str(newer / PROJECT_TEXT_FILE_NAME), edited) == ""
        (newer / export.name).write_bytes(b"Export for the other book")
        gradio_app.close_book_session(original)

        reopened = VoiceApp()
        updates = await connect(reopened, token)
        download_button = reopened.event("generate_audiobook").outputs[1]
        download = updates[reopened.event("restore_browser_session").outputs.index(download_button)]
        assert download["visible"]
        assert Path(download["value"]["path"]).read_bytes() == export.read_bytes()
        load = reopened.event("load_book")
        restored = reopened.state[load.inputs[0]._id]
        assert [g.text for g in restored.book.phrase_groups] == [g.text for g in original.book.phrase_groups]
        analyze = reopened.event("analyze_book")
        model = next(c for c in analyze.inputs if getattr(c, "label", None) == "LLM model")
        assert reopened.values[model._id] == "saved-model"
        concurrency = next(c for c in analyze.inputs if getattr(c, "label", None) == "Concurrent remote analysis requests")
        assert reopened.values[concurrency._id] == 8
        assert not reopened.values[analyze.inputs[1]._id]
        summary = next(c for c in load.outputs if getattr(c, "label", None) == "Book summary")
        assert reopened.values[summary._id] == gradio_app._book_summary(restored)
        gradio_app.close_book_session(restored)

        separate = VoiceApp()
        await connect(separate, "b" * 32)
        assert separate.state[separate.event("load_book").inputs[0]._id] is None

    asyncio.run(exercise())


def test_reimport_preserves_edits_and_range_until_source_or_segmentation_changes(tmp_path, monkeypatch):
    from ebooklib import epub

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(uploads))
    monkeypatch.setattr(gradio_app, "installed_model_choices", lambda: [("Breeze TTS 2", "venv-breeze")])

    def make_epub(directory, text):
        directory.mkdir()
        path = directory / "book.epub"
        source = epub.EpubBook()
        source.set_identifier("example")
        source.set_title("Two editions")
        source.set_language("en")
        chapter = epub.EpubHtml(title="Chapter", file_name="one.xhtml", lang="en")
        chapter.content = f"<p>{text}</p>"
        source.add_item(chapter)
        source.spine = [chapter]
        source.toc = [epub.Link("one.xhtml", "Chapter", "one")]
        source.add_item(epub.EpubNav())
        epub.write_epub(str(path), source)
        return {"path": str(path), "meta": {"_type": "gradio.FileData"}}

    first = make_epub(uploads / "first", "Rue nodded. “Go ahead.”")
    second = make_epub(uploads / "second", "Rue nodded. “Stay there.”")

    async def exercise():
        ui = VoiceApp()
        restore = ui.event("restore_browser_session")
        ui.values[restore.inputs[0]._id] = "e" * 32
        await ui.run(restore)
        load = ui.event("load_book")
        book, project_id, _, upload = load.inputs[:4]
        cast = load.outputs[1]
        ui.values[upload._id] = first
        await ui.run(load)
        named = ui.event("save_named_project")
        ui.values[named.inputs[0]._id] = "My working copy"
        await ui.run(named)
        active_id = ui.state[project_id._id]
        assert active_id
        original = ui.state[book._id]
        # Editing is why comparing only freshly segmented text would lose work here.
        original.book.title = "My edited title"
        original.book.phrase_groups[0].phrases[0].text = "A manual correction."
        attributed = AttributionsFile((RangeAttribution(0, 1, UtteranceUtil.range_text_hash(original.book, 0, 1),
                                      (UtteranceAttribution((0,), "RUE"),)),))
        edited = replace(original, attributions=attributed, roster=Roster((RosterCharacter("RUE", "Rue"),)))
        ui.state[book._id] = edited
        voices = {"RUE": RenderVoice(name="Chosen voice")}
        ui.state[cast._id] = voices
        range_controls = load.outputs[11:14]
        for component, value in zip(range_controls, (2, 2, True), strict=True):
            ui.values[component._id] = value
        ui.values[load.outputs[-1]._id] = False
        # Same bytes at a second upload path must also compare equal.
        copy = uploads / "copy.epub"
        copy.write_bytes(Path(first["path"]).read_bytes())
        ui.values[upload._id] = {**first, "path": str(copy)}
        (result,) = await ui.run(load)
        assert any("already open" in str(item) for item in result)
        assert ui.state[book._id] is edited and ui.state[cast._id] == voices
        assert ui.state[project_id._id] == active_id
        assert [ui.values[c._id] for c in range_controls] == [2, 2, True]
        assert ui.values[load.outputs[-1]._id] is False

        await ui.run(ui.event("autosave_browser_session"))
        ui.state[book._id] = None  # Gradio evicted the transient state.
        (result,) = await ui.run(load)
        assert any("Reload this page" in str(item) for item in result)
        assert ui.state[book._id] is None
        with monkeypatch.context() as restarted:
            restarted.setattr(gradio_app.ActivityPanel, "browser_for", lambda *_: None)
            (result,) = await ui.run(load)
            assert any("Reload this page" in str(item) for item in result)
            assert ui.state[book._id] is None
        disk = gradio_app.load_draft("e" * 32)
        assert disk.active_project_id == active_id and disk.project.session.attributions == attributed
        gradio_app.close_book_session(disk.project.session)
        ui.state[book._id] = edited

        # Same EPUB and a different segmentation configuration is an intentional new import.
        dialogue = next(c for c in load.inputs if getattr(c, "label", None) == "Split dialogue into separate lines")
        ui.values[dialogue._id] = not ui.values[dialogue._id]
        await ui.run(load)
        changed = ui.state[book._id]
        assert changed.book.segmentation_settings.dialog_segmentation == ui.values[dialogue._id]
        assert not changed.attributions.ranges and ui.state[project_id._id] is None
        assert ui.state[cast._id] == {} and ui.values[range_controls[0]._id] == 1

        # A different EPUB with the same filename, title and settings is likewise new.
        ui.values[upload._id] = second
        await ui.run(load)
        current = ui.state[book._id]
        assert current is not changed and "Stay there" in "".join(group.text for group in current.book.phrase_groups)
        gradio_app.close_book_session(current)

    asyncio.run(exercise())
