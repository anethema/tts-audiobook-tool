import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import wave

import pytest

gr = pytest.importorskip("gradio", minversion="6.17.3")
from gradio.state_holder import SessionState

from tts_audiobook_tool import web_series_cast, web_series_sample_panel, web_series_samples, web_voices
from tts_audiobook_tool.app_types import Book, BookSection
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.speaker_assign.attribution import AttributionsFile, RangeAttribution, UtteranceAttribution
from tts_audiobook_tool.speaker_assign.roster import Roster, RosterCharacter
from tts_audiobook_tool.speaker_assign.utterance_util import UtteranceUtil
from tts_audiobook_tool.web_backend import BookSession
from tts_audiobook_tool.web_render import RenderVoice
from tts_audiobook_tool.web_series_continuation import SeriesSpokenEnd
from tts_audiobook_tool.web_series_review_llm import SeriesDeliveryJudgment, SeriesReviewResult
from tts_audiobook_tool.web_series_sample_panel import SeriesSamplePanel
from tts_audiobook_tool.web_series_samples import SeriesSample, SeriesSource
from tts_audiobook_tool.web_voice_panel import VoicePanel


@pytest.mark.parametrize("has_saved_series", [False, True], ids=["empty", "saved-casts"])
def test_saved_cast_matches_initial_series(tmp_path, monkeypatch, has_saved_series):
    series_root, voice_root = tmp_path / "series", tmp_path / "voices"
    series_directory = web_series_cast._directory
    monkeypatch.setattr(web_series_cast, "_directory", lambda root=None, **kw: series_directory(root or series_root, **kw))
    choices = []
    default_series = None
    if has_saved_series:
        voice = web_voices.create_voice(RenderVoice(name="Reader"), root=voice_root)
        web_series_cast.save_series_role(
            "Second Series", "Nia", voice.voice_id, root=series_root, voice_root=voice_root,
        )
        web_series_cast.save_series_roles(
            "First Series", [
                web_series_cast.SeriesRoleAssignment("Book One Narrator", voice.voice_id, narrator=True),
                web_series_cast.SeriesRoleAssignment("Mara", voice.voice_id),
                web_series_cast.SeriesRoleAssignment(
                    "Sykora", voice.voice_id,
                    ("Batty", "B-31", "Subject B-31", "Princess Sykora", "Kora", "batty", "subject  B-31", "Sykora"),
                ),
            ], root=series_root, voice_root=voice_root,
        )
        default_series = "First Series"
        choices = [
            ("Narrator", ""), ("Mara", "mara"),
            ("Sykora [Batty, B-31, Subject B-31, Princess Sykora, Kora]", "sykora"),
        ]

    with gr.Blocks() as app:
        panel = SeriesSamplePanel()

    config = {component["id"]: component["props"] for component in app.config["components"]}
    assert config[panel.series._id].get("value") == default_series
    assert config[panel.saved_cast._id]["visible"] is has_saved_series
    assert config[panel.saved_role._id]["choices"] == choices
    assert config[panel.saved_role._id].get("value") is None
    assert config[panel.saved_role._id]["filterable"]
    assert config[panel.candidate._id]["filterable"]


@pytest.fixture
def series_panel(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    document_path = cache / "first.md"
    document_path.write_text("# First Book\n\nTest scene.", encoding="utf-8")
    source = cache / "first.mp3"
    source.write_bytes(b"test audiobook")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(cache))
    library_root = web_voices._library_root
    monkeypatch.setattr(web_voices, "_library_root", lambda root=None, **kw: library_root(root or tmp_path / "voices", **kw))
    series_root = web_series_cast._directory
    monkeypatch.setattr(web_series_cast, "_directory", lambda root=None, **kw: series_root(root or tmp_path / "series", **kw))
    roster = Roster((RosterCharacter("MARA", "Mara", aliases=("Captain Mara",)), RosterCharacter("NIA", "Nia")))
    section = BookSection([PhraseGroup([Phrase("I heard you coming.", Reason.SENTENCE)], is_dialog=True), *[
        PhraseGroup([Phrase(f"Mara stood quietly by door number {index}.", Reason.SENTENCE)])
        for index in range(1, 10)
    ]], title="Chapter One")
    imported = BookSession(Book([section], title="First Book"), str(tmp_path / "separate-session"))
    active = BookSession(Book([], title="Book Two"), str(tmp_path / "current-workspace"))
    narrator = SeriesSample(
        role_id="NARRATOR", start=8.0, end=20.0, transcript="The door was already open.",
        first_line=3, last_line=3, section_title="Chapter One", delivery_reason="Steady conversational pace.",
    )
    first = replace(narrator, role_id="MARA", start=21.0, end=33.0, transcript="I heard you coming.", first_line=8, last_line=8)
    second = replace(first, start=38.0, end=50.0, transcript="This is the other way in.", first_line=12, last_line=12)
    third = replace(first, start=55.0, end=67.0, transcript="We should wait here until sunrise.", first_line=11, last_line=11)
    prepared_paths = []
    extracted = []
    analysis_log = []
    review_calls = []
    continuation_saves = []

    def prepare(document, audio, *, upload_root, work_dir, **kw):
        assert (Path(document), Path(audio), Path(upload_root)) == (document_path, source, cache)
        assert work_dir.is_dir() and not work_dir.is_relative_to(cache)
        prepared_paths.append(work_dir)
        kw["on_counted_progress"]("Synchronizing Book 1", 0.5)
        return imported, SeriesSource(source, None, (source, source.stat().st_size, source.stat().st_mtime_ns),
                                      line_offset=2, line_end=12, spoken_end=SeriesSpokenEnd(11, 23, 32.0))

    def analyze(session, key, model, **kw):
        assert session is imported and session.project_dir != active.project_dir
        assert key == "saved-test-key" and model == "test-model"
        kw["on_progress"](1, 1, "Complete")
        analysis_log.append(session)
        attributions = AttributionsFile((RangeAttribution(
            0, 1, UtteranceUtil.range_text_hash(session.book, 0, 1), (UtteranceAttribution((0,), "MARA"),),
        ),))
        return replace(session, roster=roster, attributions=attributions)

    def find(session, audio, *, upload_root, model_id, for_review, **_):
        assert session.project_dir == imported.project_dir and session.roster == roster
        assert audio.path == source and Path(upload_root) == cache
        assert model_id == "venv-breeze" and for_review
        return {"NARRATOR": (narrator,), "MARA": (first, second, third)}

    def review(candidates, *, model, **_):
        assert model == "test-model"
        review_calls.append(tuple(candidates))
        return SeriesReviewResult({
            item.candidate_id: SeriesDeliveryJudgment(
                "ordinary", "Regular delivery in this scene.", "single_speaker", "One role speaks throughout.",
            ) for item in candidates
        })

    def extract(audio, sample, output_dir, *, upload_root):
        assert audio.path == source and Path(upload_root) == cache
        assert not output_dir.is_relative_to(cache)
        file = output_dir / f"{sample.first_line}.wav"
        with wave.open(str(file), "wb") as clip:
            clip.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            clip.writeframes(bytes([sample.first_line, 0]) * round(8000 * sample.duration))
        extracted.append((sample, file))
        return file

    monkeypatch.setattr(web_series_sample_panel, "prepare_series_source", prepare)
    monkeypatch.setattr(web_series_sample_panel, "load_api_key", lambda _: "saved-test-key")
    monkeypatch.setattr(web_series_sample_panel, "analyze_book_dialogue", analyze)
    monkeypatch.setattr(web_series_sample_panel, "find_series_samples", find)
    monkeypatch.setattr(web_series_sample_panel, "review_series_delivery", review)
    monkeypatch.setattr(web_series_sample_panel, "extract_series_sample", extract)
    monkeypatch.setattr(
        web_series_sample_panel, "extract_series_samples",
        lambda audio, samples, output_dir, *, upload_root: tuple(
            extract(audio, sample, output_dir, upload_root=upload_root) for sample in samples
        ),
    )
    monkeypatch.setattr(web_series_sample_panel, "save_series_continuation", lambda *args, **_: continuation_saves.append(args))
    with gr.Blocks() as app:
        book = gr.State(None)
        voices = VoicePanel()
        cast = gr.Dropdown(choices=[])
        scopes = web_series_cast.voice_scope_choices(["First Series"])
        scope = gr.Dropdown(choices=scopes, value=dict(scopes)["First Series"])
        panel = SeriesSamplePanel()
        controls = [gr.Textbox(value=value) for value in ("", "test-model", "", "https://example.invalid", "")]
        controls += [gr.Checkbox(value=False), gr.Textbox(value="medium"), gr.Number(value=1, precision=0)]
        panel.bind(
            book, voices, cast, event_options={"api_visibility": "private", "concurrency_id": "local-work"},
            analysis_inputs=controls, series_scope=scope,
        )

    app.has_launched = True
    state = SessionState(app)
    state[book._id] = active
    functions = {fn.name: fn for fn in app.fns.values()}
    browse_concurrency = {
        functions[name].concurrency_id for name in ("refresh_series_choices", "choose_series", "review_saved_voice")
    }
    assert functions["prepare_samples"].concurrency_id not in browse_concurrency

    def file_data(path):
        return {"path": str(path), "meta": {"_type": "gradio.FileData"}}

    values = {component._id: component.value for component in [*controls, panel.model, panel.language, scope]}
    values.update({panel.upload._id: file_data(source), panel.document._id: file_data(document_path), panel.series._id: "First Series"})

    async def run(name):
        fn = functions[name]
        request = gr.Request(session_hash="test-series-samples")
        inputs = [values.get(component._id) for component in fn.inputs]
        result = await app.process_api(fn, inputs, state, request=request)
        data = result["data"]
        while result["is_generating"]:
            result = await app.process_api(fn, inputs, state, request=request, iterator=result["iterator"])
            if result["is_generating"]:
                data = result["data"]
        assert state[book._id] is active
        return {component._id: entry for component, entry in zip(fn.outputs, data, strict=True)}

    yield panel, voices, cast, run, values, extracted, prepared_paths, analysis_log, source, (narrator, first, second), continuation_saves, review_calls
    web_series_sample_panel._close_source(state[panel.source_state._id])
    assert all(not directory.exists() for directory in prepared_paths)


def test_review_and_replace_preserves_other_roles_and_old_library_clip(series_panel):
    panel, voices, cast, run, values, extracted, _, _, _, (narrator, first, other), continuation_saves, _ = series_panel

    async def workflow():
        search = await run("prepare_samples")
        choices = search[panel.candidate._id]["choices"]
        assert len(choices) == 4
        assert choices[2] == ["Mara [Captain Mara] · Alternative 1 · 12.0s", "2"]
        assert "lines 3–12" in search[panel.coverage._id]["value"]
        assert "Nia" in search[panel.status._id]["value"]
        await run("add_missing_series_samples")
        originals = {role.role: role for role in web_series_cast.series_roles("First Series")}
        assert set(originals) == {"Mara", "Narrator"}
        assert originals["Mara"].aliases == ("Captain Mara",)
        assert len(originals["Mara"].options) == 3

        values[panel.candidate._id] = "2"
        preview = await run("review_series_sample")
        cached = Path(preview[panel.audio._id]["path"])
        assert preview[panel.transcript._id] == other.transcript
        assert "Only the intended speaker" in preview[panel.delivery._id]
        assert "One role speaks throughout." in preview[panel.delivery._id]
        assert "Ordinary delivery" in preview[panel.delivery._id]
        assert "Chapter One" in preview[panel.location._id]
        assert "0:00:38.0" in preview[panel.location._id]
        assert preview[panel.save._id]["value"] == "Replace preferred clip"
        values[panel.name._id] = preview[panel.name._id]

        saved = await run("add_reviewed_series_sample")
        roles = {role.role: role for role in web_series_cast.series_roles("First Series")}
        assert roles["Narrator"] == originals["Narrator"]
        assert roles["Mara"].voice_id != originals["Mara"].voice_id
        assert web_voices.load_voice(originals["Mara"].voice_id).voice.transcript == first.transcript
        voice = web_voices.load_voice(roles["Mara"].voice_id).voice
        assert voice.transcript == other.transcript
        assert Path(voice.reference_path).read_bytes() == cached.read_bytes()
        assert {voice_id for _, voice_id in saved[voices.selected._id]["choices"]} == set(web_series_cast.series_voice_ids("First Series"))
        assert saved[cast._id]["choices"] == saved[voices.selected._id]["choices"]
        assert sum(sample.start == other.start and sample.end == other.end for sample, _ in extracted) == 2
        assert all(not path.exists() for _, path in extracted)

        await run("add_missing_series_samples")
        assert {role.role: role for role in web_series_cast.series_roles("First Series")} == roles
        assert len(continuation_saves) == 3
        assert all(series == "First Series" and path.name == "first.md" for series, path, _, _ in continuation_saves)
        assert all(boundary == SeriesSpokenEnd(11, 23, 32.0) for _, _, _, boundary in continuation_saves)

        values.pop(panel.upload._id)
        values.pop(panel.document._id)
        reopened = await run("choose_series")
        assert reopened[panel.saved_cast._id]["visible"] is True
        values[panel.saved_role._id] = roles["Mara"].key
        approved = await run("review_saved_voice")
        assert approved[panel.saved_transcript._id] == other.transcript
        assert Path(approved[panel.saved_audio._id]["path"]).read_bytes() == cached.read_bytes()
        choices = approved[panel.saved_clip._id]["choices"]
        assert [voice_id for _, voice_id in choices] == list(originals["Mara"].options)
        assert "Preferred" in choices[1][0]
        values[panel.saved_clip._id] = originals["Mara"].voice_id
        audition = await run("play_saved_clip")
        assert audition[panel.saved_transcript._id] == first.transcript
        assert audition[panel.prefer_clip._id]["interactive"] is True
        preferred = await run("prefer_saved_clip")
        assert preferred[panel.prefer_clip._id]["interactive"] is False
        assert next(role for role in web_series_cast.series_roles("First Series") if role.role == "Mara").voice_id == originals["Mara"].voice_id
        values[panel.saved_role._id] = roles["Narrator"].key
        narrator_preview = await run("review_saved_voice")
        assert narrator_preview[panel.saved_transcript._id] == narrator.transcript

        web_series_cast.save_series_role("Second Series", "Captain", roles["Mara"].voice_id)
        values[panel.series._id] = "Second Series"
        switched = await run("choose_series")
        assert switched[panel.saved_cast._id]["visible"] is True
        assert switched[panel.saved_role._id]["choices"] == [["Captain", "captain"]]
        assert switched[panel.saved_role._id]["value"] is None
        assert switched[panel.saved_audio._id] is None
        assert switched[panel.saved_transcript._id] is None

        values[panel.series._id] = "Unpublished Series"
        unsaved = await run("choose_series")
        assert unsaved[panel.saved_cast._id]["visible"] is False
        assert unsaved[panel.saved_role._id]["choices"] == []

    asyncio.run(workflow())


def test_builder_preserves_existing_role_and_recognizes_its_alias_for_review(series_panel):
    panel, _, _, run, values, extracted, *_ = series_panel
    original = web_voices.create_voice(RenderVoice(name="Existing Mara voice"))
    web_series_cast.save_series_role("First Series", "Marabelle", original.voice_id, aliases=("Mara",))

    async def workflow():
        await run("prepare_samples")
        await run("add_missing_series_samples")
        assert [role.role for role in web_series_cast.series_roles("First Series")] == ["Marabelle", "Narrator"]
        assert [sample.role_id for sample, _ in extracted] == ["NARRATOR", "MARA", "MARA", "MARA"]

        values[panel.candidate._id] = "2"
        preview = await run("review_series_sample")
        assert preview[panel.save._id]["value"] == "Replace preferred clip"
        values[panel.name._id] = preview[panel.name._id]
        await run("add_reviewed_series_sample")
        marabelle = next(role for role in web_series_cast.series_roles("First Series") if role.role == "Marabelle")
        assert marabelle.aliases == ("Mara", "Captain Mara")
        assert marabelle.voice_id != original.voice_id
        assert web_voices.load_voice(original.voice_id).voice.name == "Existing Mara voice"

    asyncio.run(workflow())


def test_builder_can_audition_but_cannot_save_an_ambiguous_alias(series_panel):
    panel, _, _, run, values, extracted, *_ = series_panel
    first = web_voices.create_voice(RenderVoice(name="First voice"))
    second = web_voices.create_voice(RenderVoice(name="Second voice"))
    web_series_cast.save_series_role("First Series", "Marabelle", first.voice_id, aliases=("Mara",))
    web_series_cast.save_series_role("First Series", "Marissa", second.voice_id, aliases=("Mara",))

    async def workflow():
        await run("prepare_samples")
        result = await run("add_missing_series_samples")
        assert "ambiguous series aliases for Mara" in result[panel.status._id]["value"]
        assert [sample.role_id for sample, _ in extracted] == ["NARRATOR"]
        values[panel.candidate._id] = "2"
        preview = await run("review_series_sample")
        assert Path(preview[panel.audio._id]["path"]).is_file()
        assert preview[panel.save._id]["interactive"] is False

    asyncio.run(workflow())


def test_reuses_matching_full_epub_analysis_for_only_the_recorded_lines(tmp_path):
    first = PhraseGroup([Phrase("An unrecorded opening.", Reason.SENTENCE)])
    recorded = PhraseGroup([Phrase("I heard you coming.", Reason.SENTENCE)], is_dialog=True)
    last = PhraseGroup([Phrase("An unrecorded ending.", Reason.SENTENCE)])
    book = Book([BookSection([first, recorded, last])])
    book_hash = UtteranceUtil.range_text_hash(book, 0, 3)
    analyzed = BookSession(book, str(tmp_path / "active"), roster=Roster((RosterCharacter("MARA", "Mara"),)),
                           attributions=AttributionsFile((RangeAttribution(0, 3, book_hash, (UtteranceAttribution((1,), "MARA"),)),)))
    imported = BookSession(Book([BookSection([recorded])]), str(tmp_path / "private"))
    audio = tmp_path / "source.m4b"
    source = SeriesSource(audio, None, (audio, 0, 0), line_offset=1, line_end=2, book_text_hash=book_hash)

    reused = web_series_sample_panel._reusable_analysis(imported, analyzed, source)
    assert reused is not None and reused.project_dir == imported.project_dir
    assert reused.attributions.speaker_of_each_line(imported.book) == {0: "MARA"}
    changed = replace(analyzed, book=Book([BookSection([last, recorded, first])]))
    assert web_series_sample_panel._reusable_analysis(imported, changed, source) is None


def test_setup_reuses_matching_audio_and_rejects_stale_review(series_panel):
    panel, _, _, run, values, _, prepared, analysis, source, _, continuation_saves, review_calls = series_panel

    async def workflow():
        await run("prepare_samples")
        await run("prepare_samples")
        assert len(prepared) == 1
        assert len(analysis) == 1
        assert len(review_calls) == 1
        mara = [candidate for candidate in review_calls[0] if candidate.role_id == "MARA"]
        assert all(candidate.acoustic_evidence and candidate.before and not candidate.is_narrator for candidate in mara)
        assert any(candidate.is_narrator and candidate.role_id == "NARRATOR" for candidate in review_calls[0])
        values[panel.candidate._id] = "2"
        await run("review_series_sample")
        source.write_bytes(b"another audiobook uploaded at the same location")
        stale = await run("add_missing_series_samples")
        assert "Prepare samples again" in stale[panel.status._id]["value"]
        assert not web_series_cast.series_roles("First Series")
        assert not web_voices.list_voices()
        assert not continuation_saves
        await run("reset_source")
        assert not prepared[0].exists()

    asyncio.run(workflow())


def test_builder_rejects_an_incompatible_model_before_opening_uploads(series_panel, monkeypatch):
    panel, _, _, run, _, _, prepared, analyzed, _, _, _, reviewed = series_panel
    caps = SimpleNamespace(value=SimpleNamespace(ui={"voice_sample_max_duration_s": 8}))
    monkeypatch.setattr(web_series_samples.TtsModelType, "get_by_id", lambda _: caps)
    monkeypatch.setattr(web_series_sample_panel, "_inputs", lambda *_: pytest.fail("Opened files before checking model."))

    async def workflow():
        result = await run("prepare_samples")
        assert "allows at most 8 seconds" in result[panel.status._id]["value"]
        assert "require 10 seconds" in result[panel.status._id]["value"]
        assert not prepared and not analyzed and not reviewed

    asyncio.run(workflow())


def test_saved_picker_identifies_an_undersized_legacy_preference(series_panel):
    panel, _, _, run, values, _, _, _, source, _, _, _ = series_panel
    clip = source.with_suffix(".wav")
    with wave.open(str(clip), "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x01" * (8 * 8000))
    voice = web_voices.create_voice(
        RenderVoice(name="Old Mara", reference_path=str(clip), transcript="Old reference."), upload_root=clip.parent,
    )
    web_series_cast.save_series_role("First Series", "Mara", voice.voice_id)

    async def workflow():
        await run("choose_series")
        values[panel.saved_role._id] = "mara"
        result = await run("review_saved_voice")
        label, voice_id = result[panel.saved_clip._id]["choices"][0]
        assert voice_id == voice.voice_id
        assert "Below minimum length" in label and "Previous preference" in label
        assert Path(result[panel.saved_audio._id]["path"]).is_file()
        assert result[panel.prefer_clip._id]["interactive"] is False
        assert "at least 10 seconds" in result[panel.saved_status._id]["value"]

    asyncio.run(workflow())


def test_audio_only_builder_requires_confirmed_roles_and_groups_inferred_spellings(series_panel, monkeypatch):
    panel, _, _, run, values, _, _, analysis, _, (narrator, first, second), continuation_saves, _ = series_panel
    paired_prepare = web_series_sample_panel.prepare_series_source
    document = values.pop(panel.document._id)["path"]
    calls = []

    def prepare(audio, *, review_controls, **kwargs):
        calls.append(review_controls["model"])
        session, source = paired_prepare(document, audio, **kwargs)
        attribution = RangeAttribution(
            0, 1, UtteranceUtil.range_text_hash(session.book, 0, 1),
            (UtteranceAttribution((0,), "SIKORA"),),
        )
        return replace(
            session,
            roster=Roster((
                RosterCharacter("SIKORA", "Sikora", aliases=("Batty", "B-31")), RosterCharacter("SAKURA", "Sakura"),
            )),
            attributions=AttributionsFile((attribution,)),
        ), replace(source, spoken_end=None)

    monkeypatch.setattr(web_series_sample_panel, "_prepare_audio_only", prepare)
    monkeypatch.setattr(web_series_sample_panel, "find_series_samples", lambda *args, **kwargs: {
        "NARRATOR": (narrator,),
        "SIKORA": (replace(first, role_id="SIKORA"),),
        "SAKURA": (replace(second, role_id="SAKURA"),),
    })
    monkeypatch.setattr(web_series_sample_panel, "review_series_delivery", lambda candidates, **kwargs: SeriesReviewResult({
        item.candidate_id: SeriesDeliveryJudgment("ordinary", "Steady.", "single_speaker", "One speaker.")
        for item in candidates
    }))

    async def workflow():
        prepared = await run("prepare_samples")
        choices = prepared[panel.candidate._id]["choices"]
        assert len(choices) == 3
        assert choices[1] == ["Sikora [Batty, B-31] · Top pick · 12.0s", "1"]
        assert prepared[panel.bulk._id]["visible"] is False
        assert "check the character names inferred from audio" in prepared[panel.status._id]["value"]
        await run("prepare_samples")
        bulk = await run("add_missing_series_samples")
        assert "confirm each inferred role" in bulk[panel.status._id]["value"]
        assert calls == ["test-model"] and not analysis
        assert not web_series_cast.series_roles("First Series")

        model_control = next(key for key, value in values.items() if value == "test-model")
        values[model_control] = "different-model"
        await run("prepare_samples")
        assert calls == ["test-model", "different-model"] and not analysis
        preferred = None
        for number, inferred, transcript in (("1", "Sikora", first.transcript), ("2", "Sakura", second.transcript)):
            values[panel.candidate._id] = number
            preview = await run("review_series_sample")
            assert preview[panel.character_name._id]["value"] == inferred
            assert preview[panel.character_name._id]["visible"] is True
            assert preview[panel.transcript._id] == transcript
            values[panel.character_name._id] = "Sykora"
            values[panel.name._id] = preview[panel.name._id]
            await run("add_reviewed_series_sample")
            role, = web_series_cast.series_roles("First Series")
            assert role.role == "Sykora"
            if preferred is None:
                preferred = role.voice_id
            assert role.voice_id == preferred
        assert role.aliases == ("Batty", "B-31", "Sikora", "Sakura")
        assert len(role.options) == 2
        assert not continuation_saves

    asyncio.run(workflow())


@pytest.mark.parametrize("nia_exists", [False, True])
def test_confirmed_audio_only_name_never_redirects_to_another_roles_inferred_name(series_panel, monkeypatch, nia_exists):
    panel, _, _, run, values, _, _, _, source, (_, first, second), _, _ = series_panel
    paired_prepare = web_series_sample_panel.prepare_series_source
    document = values.pop(panel.document._id)["path"]

    def prepare(audio, *, review_controls, **kwargs):
        session, synced = paired_prepare(document, audio, **kwargs)
        attribution = RangeAttribution(
            0, 1, UtteranceUtil.range_text_hash(session.book, 0, 1), (UtteranceAttribution((0,), "MARA"),),
        )
        roster = Roster((RosterCharacter("MARA", "Mara", aliases=("Captain Mara",)), RosterCharacter("NIA", "Nia")))
        return replace(session, roster=roster, attributions=AttributionsFile((attribution,))), replace(synced, spoken_end=None)

    monkeypatch.setattr(web_series_sample_panel, "_prepare_audio_only", prepare)

    def existing(role, tone):
        clip = source.with_name(f"{role}.wav")
        with wave.open(str(clip), "wb") as audio:
            audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes([tone, 0]) * (12 * 8000))
        saved = web_voices.create_voice(
            RenderVoice(name=f"Old {role}", reference_path=str(clip), transcript=f"Old {role}."),
            upload_root=clip.parent,
        )
        web_series_cast.save_series_role(
            "First Series", role, saved.voice_id, aliases=("Captain Mara",) if role == "Mara" else (),
        )
        return saved.voice_id

    mara_voice = existing("Mara", 66)
    nia_voice = existing("Nia", 67) if nia_exists else None

    async def workflow():
        await run("prepare_samples")
        for index, name, transcript in (("1", "Nia", first.transcript), ("2", "Ren", second.transcript)):
            values[panel.candidate._id] = index
            preview = await run("review_series_sample")
            assert preview[panel.character_name._id]["value"] == "Mara"
            values[panel.character_name._id] = name
            values[panel.name._id] = preview[panel.name._id]
            result = await run("add_reviewed_series_sample")
            assert f"Saved a clip for {name}." in result[panel.status._id]["value"]
            roles = {role.role: role for role in web_series_cast.series_roles("First Series")}
            assert roles["Mara"].options == (mara_voice,)
            assert roles["Mara"].aliases == ("Captain Mara",)
            assert roles[name].aliases == ()
            assert web_voices.load_voice(roles[name].options[-1]).voice.transcript == transcript
        assert roles["Nia"].voice_id == (nia_voice or roles["Nia"].options[0])
        assert len(roles["Nia"].options) == (2 if nia_exists else 1)

    asyncio.run(workflow())


@pytest.mark.parametrize(("verdict", "speaker_fit"), [
    ("highly_performed", "single_speaker"),
    ("ordinary", "uncertain"),
    ("ordinary", "mixed"),
])
def test_builder_excludes_uncertain_mixed_or_strongly_performed_speech(series_panel, monkeypatch, verdict, speaker_fit):
    panel, _, _, run, _, _, _, _, _, _, _, _ = series_panel

    def review(candidates, **_):
        return SeriesReviewResult({
            item.candidate_id: SeriesDeliveryJudgment(
                "ordinary" if item.is_narrator else verdict, "Delivery checked.",
                "single_speaker" if item.is_narrator else speaker_fit, "Attribution checked.",
            ) for item in candidates
        })

    monkeypatch.setattr(web_series_sample_panel, "review_series_delivery", review)

    async def workflow():
        result = await run("prepare_samples")
        assert "No suitable clip for Mara" in result[panel.status._id]["value"]
        assert len(result[panel.candidate._id]["choices"]) == 1
        await run("add_missing_series_samples")
        assert [role.role for role in web_series_cast.series_roles("First Series")] == ["Narrator"]

    asyncio.run(workflow())
