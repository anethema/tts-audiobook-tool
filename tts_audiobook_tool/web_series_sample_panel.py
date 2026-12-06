"""Build a reusable series cast from a book document and its corresponding audiobook."""
from __future__ import annotations

from contextlib import nullcontext, suppress
from dataclasses import dataclass, field, replace
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock

import gradio as gr

from tts_audiobook_tool.speaker_assign.attribution import AttributionsFile, RangeAttribution
from tts_audiobook_tool.speaker_assign.roster import Roster, name_key
from tts_audiobook_tool.speaker_assign.utterance_util import UtteranceUtil
from tts_audiobook_tool.web_api_keys import StoredApiKeyError, load_api_key
from tts_audiobook_tool.web_backend import BookSession, WebBackendError, analyze_book_dialogue, close_book_session
from tts_audiobook_tool.web_book_documents import BOOK_DOCUMENT_SUFFIXES
from tts_audiobook_tool.web_character_labels import character_alias_label
from tts_audiobook_tool.web_local_tagger import local_qwen
from tts_audiobook_tool.web_model_setup import model_profiles
from tts_audiobook_tool.web_render import RenderVoice
from tts_audiobook_tool.web_runtime_settings import WebRuntimeSettingsError, load_runtime_settings
from tts_audiobook_tool.web_series_cast import (
    MAX_SERIES_REFERENCES, SERIES_REFERENCE_MINIMUM, SeriesCastError, SeriesRoleAssignment, ambiguous_series_roles,
    confirmed_series_role, list_series, matching_series_roles, save_series_reference_sets, select_series_reference,
    series_reference_duration, series_roles,
)
from tts_audiobook_tool.web_series_continuation import SeriesContinuationError, save_series_continuation
from tts_audiobook_tool.web_series_review_llm import SeriesDeliveryJudgment, review_series_delivery
from tts_audiobook_tool.web_series_samples import (
    SeriesSample, WebSeriesSampleError, extract_series_sample, extract_series_samples, find_series_samples,
    rank_series_sample_reviews, reference_duration_limits, reference_minimum_duration, series_sample_review_candidates,
)
from tts_audiobook_tool.web_series_source import SeriesSource, prepare_series_source
from tts_audiobook_tool.web_tools import AUDIO_SUFFIXES, WebToolsError, _uploaded_file
from tts_audiobook_tool.web_voice_panel import voice_status
from tts_audiobook_tool.web_voices import WebVoiceError, delete_voice, import_voices, load_voice


_DEFAULT_MODEL = "venv-breeze"
_LOG = logging.getLogger(__name__)
_REVIEW_CONTROLS = ("key", "model", "reasoning", "endpoint", "settings_json", "use_qwen", "thinking", "concurrency")


@dataclass(frozen=True)
class _Inputs:
    document: Path | None
    audio: Path
    revisions: tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int]]
    language: str


@dataclass
class _Prepared:
    inputs: _Inputs
    directory: TemporaryDirectory
    session: BookSession
    audio: SeriesSource
    analyzed: bool = False
    audio_only_settings: tuple | None = None
    shortlists: dict[str, dict[str, tuple[SeriesSample, ...]]] = field(default_factory=dict)
    reviews: dict[tuple, dict[str, SeriesDeliveryJudgment]] = field(default_factory=dict)


@dataclass(frozen=True)
class _Candidate:
    sample: SeriesSample
    role: str
    aliases: tuple[str, ...]
    narrator: bool
    number: int


@dataclass(frozen=True)
class _Search:
    prepared: _Prepared
    model_id: str
    candidates: tuple[_Candidate, ...]


@dataclass(frozen=True)
class _Review:
    search: _Search
    candidate_id: str
    audio: str
    series_key: str
    existing: SeriesRoleAssignment | None


def _close_source(prepared: _Prepared | None) -> None:
    if prepared is not None:
        close_book_session(prepared.session)
        prepared.directory.cleanup()


def _file_stamp(path: Path) -> tuple[int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _inputs(document, audio, language, upload_root) -> _Inputs:
    if not audio:
        raise WebSeriesSampleError("Upload the Book 1 audiobook.")
    document_path = _uploaded_file(document, upload_root, BOOK_DOCUMENT_SUFFIXES) if document else None
    audio_path = _uploaded_file(audio, upload_root, AUDIO_SUFFIXES)
    revision = _file_stamp(document_path) if document_path is not None else None
    return _Inputs(document_path, audio_path, (revision, _file_stamp(audio_path)), (language or "").strip() or "en")


def _prepare_audio_only(audio, **kwargs):
    from tts_audiobook_tool.web_series_audio_only import prepare_audio_only_series_source

    return prepare_audio_only_series_source(audio, **kwargs)


def _audio_only_settings(controls: tuple) -> tuple:
    try:
        runtime = load_runtime_settings()
    except WebRuntimeSettingsError as exc:
        raise WebSeriesSampleError(str(exc)) from exc
    return (*controls[1:-1], runtime.whisper_variant, runtime.whisper_device, runtime.force_cpu)


def _reusable_analysis(
    session: BookSession, active: BookSession | None, source: SeriesSource,
) -> BookSession | None:
    if active is None or active.roster is None or active.language_code != session.language_code:
        return None
    count = len(active.book.phrase_groups)
    if (not source.book_text_hash or not count
            or UtteranceUtil.range_text_hash(active.book, 0, count) != source.book_text_hash):
        return None
    line_offset, line_end = source.line_offset, source.line_end
    active_groups = active.book.phrase_groups[line_offset:line_end]
    if len(active_groups) != len(session.book.phrase_groups):
        return None
    pairs = zip(session.book.phrase_groups, active_groups, strict=True)
    if any((left.text, left.is_dialog) != (right.text, right.is_dialog) for left, right in pairs):
        return None
    line_end = line_offset + len(active_groups)
    utterances = tuple(
        replace(utterance, lines=tuple(line - line_offset for line in utterance.lines))
        for utterance in active.attributions.by_first_line(active.book).values()
        if all(line_offset <= line < line_end for line in utterance.lines)
    )
    length = len(active_groups)
    coverage = RangeAttribution(0, length, UtteranceUtil.range_text_hash(session.book, 0, length), utterances)
    candidate = replace(session, roster=active.roster, attributions=AttributionsFile((coverage,)))
    return candidate if _fully_attributed(candidate) else None


def _fully_attributed(session: BookSession) -> bool:
    speakers = session.attributions.speaker_of_each_line(session.book)
    return all(index in speakers for index in session.book.dialog_line_indices())


def _stop_if_requested(cancel: Event) -> None:
    if cancel.is_set():
        raise WebSeriesSampleError("Stopped. Prepare samples again to continue.")


def _analyze_source(session, cancel, report, key, model, reasoning, endpoint, settings_json, use_qwen, thinking,
                    concurrency):
    secret = "" if use_qwen else (key or "").strip()
    try:
        if not use_qwen and not secret:
            secret = load_api_key(endpoint or "")
        if secret and secret in (endpoint or ""):
            raise WebBackendError("Remove the API key from the chat completions URL.")

        def report_analysis(done, total, detail):
            _stop_if_requested(cancel)
            report(f"Analyzing Book 1 · {detail}", done / max(1, total))

        with local_qwen(lambda _: None, thinking=thinking, cancel_event=cancel) if use_qwen else nullcontext() as tagger:
            return analyze_book_dialogue(
                session, secret, model, effort=reasoning or "", endpoint=endpoint, settings_json=settings_json or "",
                local_tagger=tagger, request_concurrency=1 if use_qwen else concurrency, on_progress=report_analysis,
                cancel_event=cancel,
            )
    except (StoredApiKeyError, WebBackendError) as exc:
        message = str(exc)
        if secret:
            message = message.replace(secret, "[redacted]")
        raise WebSeriesSampleError(message) from None


def _review_source(prepared, model_id, shortlist, cancel, report, key, model, reasoning, endpoint, settings_json,
                   use_qwen, thinking, concurrency):
    candidates = series_sample_review_candidates(prepared.session, shortlist, line_offset=prepared.audio.line_offset)
    judgments = prepared.reviews.setdefault((model_id, model, reasoning, endpoint, settings_json, use_qwen, thinking), {})
    pending = [item for item in candidates if item.candidate_id not in judgments]
    notice = ""
    if pending:
        try:
            result = review_series_delivery(
                pending, key=key, model=model, reasoning=reasoning, endpoint=endpoint, settings_json=settings_json,
                use_qwen=use_qwen, thinking=thinking, concurrency=concurrency, cancel_event=cancel,
                on_progress=lambda done, total: report("Reviewing sample speakers and delivery…", done / max(1, total)),
            )
        except Exception as exc:
            _stop_if_requested(cancel)
            _LOG.error("The series language-model sample review failed (%s)", type(exc).__name__)
            notice = "Language-model speaker and delivery review was unavailable."
        else:
            judgments.update(result.judgments)
            if result.cancelled:
                raise WebSeriesSampleError("Stopped. Prepare samples again to continue reviewing clips.")
            notice = result.notice
    return rank_series_sample_reviews(shortlist, judgments, model_id=model_id), notice


_VERDICT_LABELS = {
    "ordinary": "Ordinary delivery",
    "mildly_expressive": "Mildly expressive delivery",
    "highly_performed": "Strongly performed delivery",
    "impersonated": "Imitation or altered voice",
    "uncertain": "Uncertain delivery",
}

_SPEAKER_FIT_LABELS = {
    "single_speaker": "Only the intended speaker",
    "mixed": "Another speaker or narrator is present",
    "uncertain": "Speaker fit uncertain",
}


def _delivery_details(sample: SeriesSample, alternatives: int) -> str:
    parts = [sample.delivery_reason, *sample.delivery_cautions]
    if sample.review_speaker_fit:
        speaker_fit = _SPEAKER_FIT_LABELS.get(sample.review_speaker_fit, "Speaker fit uncertain")
        parts.append(f"Language-model speaker review · {speaker_fit}")
        parts.append(sample.review_speaker_reason)
    else:
        parts.append("Language-model speaker review unavailable for this clip.")
    if sample.review_verdict:
        verdict = _VERDICT_LABELS.get(sample.review_verdict, "Uncertain delivery")
        parts.append(f"Language-model delivery review · {verdict}")
        parts.append(sample.review_reason)
    else:
        parts.append("Delivery ranked using audio and book context.")
    if not sample.auto_save:
        parts.append("Listen before saving this voice. Bulk save skips this clip.")
    if not alternatives:
        parts.append("Only one distinct usable clip was found for this voice.")
    return "\n".join(dict.fromkeys(part for part in parts if part))


def _roles(session: BookSession) -> dict[str, tuple[str, tuple[str, ...], bool]]:
    roles = {"NARRATOR": ("Narrator", (), True)}
    if session.roster is None:
        return roles
    for character in session.roster.characters:
        name = "Narrator" if character.is_narrator else (_role_label(character.name) or character.id)
        aliases = tuple(alias for value in character.aliases if (alias := _role_label(value)))
        roles[character.id] = (name, aliases, character.is_narrator)
    return roles


def _role_label(value: str) -> str:
    return " ".join(value.replace("\x00", "").split())[:200].rstrip()


def _library_name(series: str, role: str) -> str:
    role = " ".join(role.replace("\x00", "").split())[:85].rstrip()
    series = " ".join(series.split())[:97 - len(role)].rstrip()
    return f"{series} — {role}"


def _clock(seconds: float) -> str:
    minutes, remainder = divmod(round(seconds * 10), 600)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{remainder // 10:02}.{remainder % 10}"


def _describe_coverage(session: BookSession, audio: SeriesSource) -> str | None:
    if audio.line_end is None:
        return None
    first = audio.line_offset + 1
    lines = f"line {first:,}" if first == audio.line_end else f"lines {first:,}–{audio.line_end:,}"
    titles = [section.title.strip() for section in session.book.sections if section.title.strip()]
    span = ""
    if titles:
        span = f" ({titles[0]})" if titles[0] == titles[-1] else f" ({titles[0]} to {titles[-1]})"
    return f"The recording matches book {lines}{span}."


def _normalize_series_name(value: str | None) -> str:
    name = (value or "").strip()
    if not name or len(name) > 200 or len(name.splitlines()) != 1 or "\x00" in name:
        raise WebSeriesSampleError("Enter a series name of up to 200 characters on one line.")
    return name


def _saved_role_choices(series: str | None) -> list[tuple[str, str]]:
    roles = series_roles(series) if series and series.strip() else ()
    return [(character_alias_label("Narrator" if role.narrator else role.role, role.aliases), role.key) for role in roles]


def _saved_reference_choices(role: SeriesRoleAssignment | None) -> list[tuple[str, str]]:
    choices = []
    for number, voice_id in enumerate(role.options if role else (), 1):
        try:
            duration = series_reference_duration(load_voice(voice_id).voice)
        except WebVoiceError:
            duration = None
        details = f"{duration:.1f}s" if duration is not None else "Audio unavailable"
        eligible = duration is not None and duration >= SERIES_REFERENCE_MINIMUM
        if duration is not None and not eligible:
            details += " · Below minimum length"
        if voice_id == role.voice_id:
            details += " · Preferred" if eligible else " · Previous preference"
        choices.append((f"Clip {number} · {details}", voice_id))
    return choices


def _saved_role(series: str | None, role_key: str | None) -> SeriesRoleAssignment | None:
    if series and role_key is not None:
        return next((role for role in series_roles(series) if role.key == role_key), None)
    return None


def _source_location(sample: SeriesSample) -> str:
    lines = f"Line {sample.first_line}" if sample.first_line == sample.last_line else f"Lines {sample.first_line}–{sample.last_line}"
    return " · ".join(part for part in (sample.section_title, lines, f"{_clock(sample.start)}–{_clock(sample.end)}") if part)


def _eligible_refs(role: SeriesRoleAssignment | None, minimum: float) -> dict[str, str]:
    eligible = {}
    for voice_id in role.options if role else ():
        try:
            voice = load_voice(voice_id).voice
        except WebVoiceError:
            continue
        duration = series_reference_duration(voice)
        if duration is not None and duration >= minimum:
            eligible[voice_id] = voice.reference_path
    return eligible


def _missing_roles(series, candidates, minimum):
    known = series_roles(series)
    identities = [(candidate.role, candidate.aliases, candidate.narrator) for candidate in candidates]
    conflicts = ambiguous_series_roles(identities)
    missing = []
    ambiguous = []
    for position, (candidate, identity) in enumerate(zip(candidates, identities, strict=True)):
        matches = matching_series_roles(known, *identity)
        if position in conflicts or len(matches) > 1:
            ambiguous.append(candidate)
        elif not matches or len(_eligible_refs(matches[0], minimum)) < MAX_SERIES_REFERENCES:
            missing.append(candidate)
    return missing, ambiguous


def _existing_role(series, candidate, *, known=None, confirmed_name=False):
    if known is None:
        known = series_roles(series)
    if confirmed_name:
        return confirmed_series_role(known, candidate.role, candidate.narrator)
    identity = candidate.role, candidate.aliases, candidate.narrator
    matches = matching_series_roles(known, *identity)
    if len(matches) > 1:
        raise SeriesCastError(f"{candidate.role} has an ambiguous series alias. Review the saved cast.")
    return matches[0] if matches else None


def _save_references(series, clips, *, upload_root, minimum, make_preferred=False, expected_role=..., confirmed_names=False):
    if not clips:
        return ()
    candidates = {}
    for item, _, _ in clips:
        candidates.setdefault(item.sample.role_id, item)
    known = series_roles(series)
    prior_roles = {
        role: _existing_role(series, item, known=known, confirmed_name=confirmed_names)
        for role, item in candidates.items()
    }
    if expected_role is not ... and (len(clips) != 1 or next(iter(prior_roles.values())) != expected_role):
        raise SeriesCastError("The saved cast changed. Review the current references and try again.")
    options_by_role = {role: _eligible_refs(prior, minimum) for role, prior in prior_roles.items()}
    added = import_voices(
        [RenderVoice(reference_path=str(path), transcript=candidate.sample.transcript, name=name)
         for candidate, path, name in clips], upload_root=upload_root,
    )
    if not added:
        return ()
    linked_ids = ()
    try:
        assignments = {}
        expected = {}
        for (candidate, _, _), new in zip(clips, added, strict=True):
            role_id = candidate.sample.role_id
            prior = prior_roles[role_id]
            options = options_by_role[role_id]
            if not make_preferred and len(options) >= MAX_SERIES_REFERENCES:
                continue
            path = load_voice(new.voice_id).voice.reference_path
            chosen = next((voice_id for voice_id, existing_path in options.items() if path == existing_path), None)
            if chosen is not None and not make_preferred:
                continue
            if chosen is None:
                if len(options) == MAX_SERIES_REFERENCES:
                    options.pop(prior.voice_id if prior.voice_id in options else next(iter(options)))
                chosen = new.voice_id
                options[chosen] = path
            preferred = (chosen if make_preferred else
                         prior.voice_id if prior and prior.voice_id in options else next(iter(options)))
            proposal = SeriesRoleAssignment(candidate.role, preferred, candidate.aliases, candidate.narrator, tuple(options))
            assignments[role_id] = proposal
            expected[proposal.key] = prior
        linked_ids = save_series_reference_sets(
            series, assignments.values(), expected=expected, minimum_duration=minimum, confirmed_names=confirmed_names,
        )
    finally:
        for voice in added:
            if voice.voice_id not in linked_ids:
                with suppress(WebVoiceError):
                    delete_voice(voice.voice_id)
    return tuple(voice.voice_id for voice in added if voice.voice_id in linked_ids) if not make_preferred else linked_ids


class SeriesSamplePanel:
    def __init__(self):
        gr.Markdown(
            "Build a saved cast from Book 1's audiobook. The matching text helps identify speakers and enables "
            "**Continue from a recording**."
        )
        series_names = []
        default_series = None
        saved_role_choices = []
        try:
            series_names = list_series()
            default_series = series_names[0] if series_names else None
            saved_role_choices = _saved_role_choices(default_series)
        except SeriesCastError:
            _LOG.warning("Could not load the saved series cast", exc_info=True)
        with gr.Row():
            self.series = gr.Dropdown(
                label="Series name", choices=series_names, value=default_series, allow_custom_value=True, interactive=True,
            )
            models = [(profile.label, profile.model_id) for profile in model_profiles() if profile.catalog_id]
            self.model = gr.Dropdown(
                choices=models, value=_DEFAULT_MODEL, label="Target speech model",
                info="Each reference needs at least 10 seconds of speech or the model's minimum, if longer.", interactive=True,
            )
            self.language = gr.Textbox(value="en", label="Book 1 language code", scale=0, min_width=170)
        with gr.Accordion("Saved cast", visible=bool(saved_role_choices), open=True) as self.saved_cast:
            self.saved_role = gr.Dropdown(
                label="Character or narrator", choices=saved_role_choices, value=None, interactive=True,
                info="Choose a role to play and compare its saved clips.",
            )
            with gr.Row():
                self.saved_clip = gr.Dropdown(label="Saved clip", choices=[], value=None, interactive=True, scale=3)
                self.prefer_clip = gr.Button("Use this clip for the series", interactive=False)
            self.saved_audio = gr.Audio(label="Saved reference clip", type="filepath", interactive=False, buttons=[])
            self.saved_transcript = gr.Textbox(label="Saved reference transcript", interactive=False, lines=3)
        self.saved_status = gr.Textbox(label="Saved cast status", interactive=False, visible=False)
        with gr.Row():
            self.document = gr.File(label="Book 1 text (optional)", file_types=list(BOOK_DOCUMENT_SUFFIXES), type="filepath")
            self.upload = gr.File(label="Book 1 audiobook", file_types=list(AUDIO_SUFFIXES), type="filepath")
        gr.Markdown("Uses saved Whisper preferences from **Settings** and speaker analysis settings from **Character Voices**.")
        with gr.Row():
            self.find = gr.Button("Prepare voice samples", variant="primary")
            self.stop = gr.Button("Stop", visible=False)
        self.status = gr.Textbox(label="Series builder status", interactive=False, visible=False, lines=3)
        self.coverage = gr.Textbox(label="Recorded text coverage", interactive=False, visible=False)
        self.candidate = gr.Dropdown(label="Sample to review", choices=[], interactive=True, visible=False)
        with gr.Group(visible=False) as self.review_fields:
            self.location = gr.Textbox(label="Source location", interactive=False)
            self.audio = gr.Audio(label="Reference clip", type="filepath", interactive=False, buttons=[])
            self.transcript = gr.Textbox(label="Reference transcript", interactive=False, lines=3)
            self.delivery = gr.Textbox(label="Delivery assessment", interactive=False, lines=3)
            self.character_name = gr.Textbox(
                label="Character name to save", visible=False, max_length=200,
                info="Correct the inferred name here. Enter the same name to add clips to an existing character.",
            )
            with gr.Row():
                self.name = gr.Textbox(label="Voice library name", max_length=100, scale=3)
                self.save = gr.Button("Save reviewed voice to series", variant="primary")
        self.bulk = gr.Button("Save up to three eligible clips per role", visible=False)
        self.source_state = gr.State(None, delete_callback=_close_source)
        self.search_state = gr.State(None)
        self.review_state = gr.State(None)

    def bind(self, book, voice_panel, cast_selector, *, event_options, analysis_inputs, series_scope=None):
        upload_root = self.upload.GRADIO_CACHE
        source_inputs = [self.document, self.upload, self.language]
        review_outputs = [self.review_state, self.review_fields, self.location, self.audio, self.transcript,
                          self.delivery, self.character_name, self.name, self.save]
        search_outputs = [self.search_state, self.coverage, self.candidate, self.bulk, *review_outputs]
        clip_outputs = [self.saved_audio, self.saved_transcript, self.prefer_clip, self.saved_status]
        saved_role_outputs = [self.saved_clip, *clip_outputs]
        saved_cast_outputs = [self.saved_cast, self.saved_role, *saved_role_outputs]
        save_outputs = [*voice_panel.selection_outputs, cast_selector, self.series, *saved_cast_outputs, self.status]
        blank_review = (None, gr.update(visible=False), None, None, None, None,
                        gr.update(value=None, visible=False), None, gr.skip())
        blank_search = (None, voice_status(), gr.update(choices=[], value=None, visible=False),
                        gr.update(visible=False), *blank_review)
        working = {}
        lock = Lock()

        def stop_series(request: gr.Request):
            with lock:
                if cancel := working.get(request.session_hash):
                    cancel.set()

        def reset_source(prepared, document, audio, language):
            try:
                if prepared and prepared.inputs == _inputs(document, audio, language, upload_root):
                    return tuple(gr.skip() for _ in range(len(search_outputs) + 2))
            except (WebSeriesSampleError, WebToolsError, OSError):
                pass
            _close_source(prepared)
            return None, *blank_search, voice_status()

        def current_search(search, document, audio, language, model_id):
            if (search is None or search.model_id != model_id
                    or search.prepared.inputs != _inputs(document, audio, language, upload_root)):
                raise WebSeriesSampleError("Prepare samples again for the current source and target speech model.")
            return search

        def prepare_samples(prepared, active, series, document, audio, language, model_id,
                            request: gr.Request, progress=gr.Progress(), *controls):
            hidden_stop = gr.update(visible=False)
            ready = gr.update(interactive=True)
            cancel = Event()

            def report(message, fraction=0):
                _stop_if_requested(cancel)
                progress(fraction, desc=message)

            try:
                _normalize_series_name(series)
                reference_duration_limits(model_id)
                inputs = _inputs(document, audio, language, upload_root)
            except (WebSeriesSampleError, WebToolsError) as exc:
                yield gr.skip(), *blank_search, voice_status(str(exc)), ready, hidden_stop
                return
            except OSError:
                yield gr.skip(), *blank_search, voice_status("Could not read the uploaded source files."), ready, hidden_stop
                return

            with lock:
                working[request.session_hash] = cancel
            pending = None
            published = False
            try:
                yield (gr.skip(), *blank_search, voice_status("Preparing Book 1…"),
                       gr.update(interactive=False), gr.update(visible=True))
                try:
                    audio_only_settings = _audio_only_settings(controls) if inputs.document is None else None
                    if (prepared is None or prepared.inputs != inputs
                            or prepared.audio_only_settings != audio_only_settings):
                        _close_source(prepared)
                        prepared = None
                        pending = TemporaryDirectory(prefix="audiobook-series-")
                        options = dict(
                            upload_root=upload_root, work_dir=Path(pending.name), language=inputs.language,
                            on_progress=report, on_counted_progress=report, cancel_event=cancel,
                        )
                        if inputs.document is None:
                            analysis_options = dict(zip(_REVIEW_CONTROLS, controls, strict=True))
                            session, source = _prepare_audio_only(audio, review_controls=analysis_options, **options)
                            prepared = _Prepared(
                                inputs, pending, session, source, analyzed=_fully_attributed(session),
                                audio_only_settings=audio_only_settings,
                            )
                        else:
                            session, source = prepare_series_source(document, audio, **options)
                            prepared = _Prepared(inputs, pending, session, source)
                    _stop_if_requested(cancel)
                    if inputs.document is not None and not prepared.analyzed:
                        if not prepared.session.book.dialog_line_indices():
                            prepared.session = replace(prepared.session, roster=prepared.session.roster or Roster(()))
                        elif reused := _reusable_analysis(prepared.session, active, prepared.audio):
                            prepared.session = reused
                        else:
                            yield gr.skip(), *blank_search, voice_status("Analyzing characters in Book 1…"), gr.skip(), gr.skip()
                            prepared.session = _analyze_source(prepared.session, cancel, report, *controls)
                        prepared.analyzed = _fully_attributed(prepared.session)
                        prepared.shortlists.clear()
                    shortlist = prepared.shortlists.get(model_id)
                    if shortlist is None:
                        report("Finding single-speaker references…")
                        shortlist = find_series_samples(
                            prepared.session, prepared.audio, upload_root=upload_root, model_id=model_id,
                            for_review=True, cancel_event=cancel, on_progress=report,
                        )
                        prepared.shortlists[model_id] = shortlist
                    if shortlist:
                        yield gr.skip(), *blank_search, voice_status("Reviewing delivery in shortlisted clips…"), gr.skip(), gr.skip()
                    options, review_notice = _review_source(prepared, model_id, shortlist, cancel, report, *controls)
                    _stop_if_requested(cancel)
                    roles = _roles(prepared.session)
                    candidates = tuple(
                        _Candidate(sample, *roles.get(role_id, (role_id, (), False)), number)
                        for role_id, samples in options.items() for number, sample in enumerate(samples, start=1)
                    )
                    missing = sorted({role for role_id, (role, _, _) in roles.items() if role_id not in options}
                                     - {candidate.role for candidate in candidates}, key=str.casefold)
                    message = (f"Found {len(candidates)} clips for {len(options)} voices." if candidates
                               else "No suitable samples were found for this book and speech model.")
                    if not prepared.analyzed:
                        message += " Some dialogue is still unassigned."
                        if inputs.document is not None:
                            message += " Prepare samples again to resume analysis."
                    if inputs.document is None:
                        message += " Audition the clips and check the character names inferred from audio before saving each one."
                    if missing:
                        message += " No suitable clip for " + ", ".join(missing) + "."
                    fewer = sum(len(samples) < MAX_SERIES_REFERENCES for samples in options.values())
                    if fewer:
                        message += f" {fewer} roles have fewer than three qualifying clips."
                    if review_notice:
                        message += " " + review_notice
                    if candidates:
                        message += " Saved voices will be available under Apply series cast in Book 2."
                    search = _Search(prepared, model_id, candidates)
                    choices = []
                    for index, item in enumerate(candidates):
                        label = "Top pick" if item.sample.auto_save else "Review required"
                        if item.number > 1:
                            label = f"Alternative {item.number - 1}"
                        role_label = character_alias_label(item.role, item.aliases)
                        choices.append((f"{role_label} · {label} · {item.sample.duration:.1f}s", str(index)))
                    outputs = (search, voice_status(_describe_coverage(prepared.session, prepared.audio)),
                               gr.update(choices=choices, value=None, visible=bool(choices)),
                               gr.update(visible=bool(choices) and inputs.document is not None), *blank_review)
                except (WebSeriesSampleError, WebToolsError) as exc:
                    message, outputs = str(exc), blank_search
                except Exception as exc:
                    _LOG.error("Preparing Book 1 for the series builder failed (%s)", type(exc).__name__)
                    message, outputs = "Could not prepare Book 1. Check the source files and analysis settings.", blank_search
                published = prepared is not None
                yield prepared, *outputs, voice_status(message), ready, hidden_stop
            finally:
                with lock:
                    working.pop(request.session_hash, None)
                if pending is not None and not published:
                    if prepared is not None:
                        _close_source(prepared)
                    else:
                        pending.cleanup()

        def review_series_sample(search, candidate_id, series, document, audio, language, model_id):
            if candidate_id is None:
                return *blank_review, voice_status()
            try:
                series = _normalize_series_name(series)
                search = current_search(search, document, audio, language, model_id)
                candidate = search.candidates[int(candidate_id)]
                audio_only = search.prepared.inputs.document is None
                existing = save_problem = None
                try:
                    existing = _existing_role(series, candidate)
                except SeriesCastError as exc:
                    if not audio_only:
                        save_problem = str(exc)
                with TemporaryDirectory(prefix="audiobook-voice-review-") as staging:
                    clip = extract_series_sample(search.prepared.audio, candidate.sample, Path(staging), upload_root=upload_root)
                    cached = self.audio.move_resource_to_block_cache(str(clip))
                    if not cached:
                        raise WebSeriesSampleError("Could not prepare the reference preview.")
            except (WebSeriesSampleError, WebToolsError, SeriesCastError) as exc:
                return *blank_review, voice_status(str(exc))
            except (OSError, IndexError, ValueError):
                return *blank_review, voice_status("Could not open this sample. Prepare samples again and retry.")

            sample = candidate.sample
            sources = sample.source_parts or (sample,)
            location = "\n".join(_source_location(part) for part in sources)
            if len(sources) > 1:
                location = f"Joined reference · {sample.duration:.1f}s\n{location}"
            minimum = reference_minimum_duration(model_id)
            if sample.duration < minimum:
                save_problem = f"This reference needs to be at least {minimum:g} seconds."
            elif not sample.auto_save:
                save_problem = "This clip needs a clearer speaker or steadier delivery before it can be saved."
            action = ("Replace preferred clip" if len(_eligible_refs(existing, minimum)) == MAX_SERIES_REFERENCES
                      else "Save as preferred clip")
            if audio_only:
                action = "Save this clip" if candidate.narrator else "Confirm name and save clip"
            alternatives = sum(item.sample.role_id == sample.role_id for item in search.candidates) - 1
            character_name = existing.role if audio_only and existing else candidate.role
            return (_Review(search, candidate_id, cached, name_key(series), existing), gr.update(visible=True), location,
                    cached, sample.transcript, _delivery_details(sample, alternatives),
                    gr.update(value=character_name, visible=audio_only and not candidate.narrator),
                    _library_name(series, character_name),
                    gr.update(value=action, interactive=save_problem is None),
                    voice_status(save_problem) if save_problem else gr.skip())

        def saved(series, prepared, narrator_voice, cast_voice, scope, message):
            updates = voice_panel.refresh(narrator_voice, cast_voice, series=scope)
            names = list_series()
            series = next((name for name in names if name_key(name) == name_key(series)), series)
            if series in names and prepared.inputs.document is not None:
                inputs = prepared.inputs
                try:
                    if (_file_stamp(inputs.document), _file_stamp(inputs.audio)) != inputs.revisions:
                        raise SeriesContinuationError("The uploaded source files changed. Prepare them again.")
                    save_series_continuation(
                        series, inputs.document, prepared.session, prepared.audio.spoken_end,
                        text_hash=prepared.audio.book_text_hash,
                    )
                    if prepared.audio.spoken_end is not None:
                        message += " Saved the recording endpoint for continuation."
                except SeriesContinuationError as exc:
                    message += f" Could not save the audiobook position. {exc}"
                except OSError:
                    message += " Could not save the audiobook position because the source files are unavailable."
            return *updates, gr.update(choices=names, value=series), *show_saved_cast(series), voice_status(message)

        def show_saved_cast(series, error=None):
            choices = _saved_role_choices(series)
            return (gr.update(visible=bool(choices)), gr.update(choices=choices, value=None),
                    gr.update(choices=[], value=None), None, None, gr.update(interactive=False), voice_status(error))

        def choose_series(series):
            try:
                cast = show_saved_cast(series)
            except SeriesCastError as exc:
                cast = show_saved_cast(None, str(exc))
            return *cast, gr.update(value=None), *blank_review

        def _saved_clip_audio(role, voice_id):
            if role is None or voice_id is None:
                return None, None, gr.update(interactive=False), voice_status()
            if voice_id not in role.options:
                raise WebSeriesSampleError("Choose a clip for the selected role.")
            voice = load_voice(voice_id).voice
            cached = self.saved_audio.move_resource_to_block_cache(voice.reference_path)
            duration = series_reference_duration(voice)
            if cached is None:
                status = "This saved voice has no reference clip."
            elif duration is None or duration < SERIES_REFERENCE_MINIMUM:
                status = f"A replacement of at least {SERIES_REFERENCE_MINIMUM:g} seconds is needed for series casting."
            else:
                status = None
            return cached, voice.transcript, gr.update(interactive=status is None and voice_id != role.voice_id), voice_status(status)

        def review_saved_voice(series, role_key):
            choices = []
            try:
                role = _saved_role(series, role_key)
                choices = _saved_reference_choices(role)
                voice_id = role.voice_id if role else None
                return gr.update(choices=choices, value=voice_id), *_saved_clip_audio(role, voice_id)
            except (WebVoiceError, SeriesCastError, WebSeriesSampleError) as exc:
                message = str(exc)
            except OSError:
                message = "Could not open the saved reference clip."
            return gr.update(choices=choices, value=None), None, None, gr.update(interactive=False), voice_status(message)

        def play_saved_clip(series, role_key, voice_id):
            try:
                return _saved_clip_audio(_saved_role(series, role_key), voice_id)
            except (WebVoiceError, SeriesCastError, WebSeriesSampleError) as exc:
                return None, None, gr.update(interactive=False), voice_status(str(exc))
            except OSError:
                return None, None, gr.update(interactive=False), voice_status("Could not open the saved reference clip.")

        def prefer_saved_clip(series, role_key, voice_id):
            try:
                select_series_reference(series, role_key, voice_id)
                choices, audio, transcript, button, _ = review_saved_voice(series, role_key)
                return choices, audio, transcript, button, voice_status("Preferred clip saved for this role.")
            except (SeriesCastError, WebVoiceError) as exc:
                return *(gr.skip() for _ in range(len(saved_role_outputs) - 1)), voice_status(str(exc))

        def add_reviewed_series_sample(search, review, candidate_id, name, character_name, series, document, audio, language, model_id,
                                       narrator_voice, cast_voice, scope=None):
            unchanged = tuple(gr.skip() for _ in save_outputs[:-1])
            try:
                series = _normalize_series_name(series)
                search = current_search(search, document, audio, language, model_id)
                if (review is None or review.search is not search or review.candidate_id != candidate_id
                        or review.series_key != name_key(series)):
                    raise WebSeriesSampleError("Choose a sample to review first.")
                candidate = search.candidates[int(candidate_id)]
                audio_only = search.prepared.inputs.document is None
                if audio_only and not candidate.narrator:
                    confirmed_name = (character_name or "").strip()
                    if not confirmed_name or len(confirmed_name) > 200 or len(confirmed_name.splitlines()) != 1 or "\x00" in confirmed_name:
                        raise WebSeriesSampleError("Enter the confirmed character name on one line.")
                    shown_name = review.existing.role if review.existing else candidate.role
                    if name == _library_name(series, shown_name):
                        name = _library_name(series, confirmed_name)
                    aliases = candidate.aliases
                    if name_key(confirmed_name) != name_key(candidate.role):
                        aliases = (*aliases, candidate.role)
                    candidate = replace(candidate, role=confirmed_name, aliases=aliases)
                existing = _existing_role(series, candidate, confirmed_name=audio_only)
                if not audio_only and existing != review.existing:
                    raise WebSeriesSampleError("This series role changed. Select the sample again to review the current action.")
                minimum = reference_minimum_duration(model_id)
                if candidate.sample.duration < minimum:
                    raise WebSeriesSampleError(f"This reference needs to be at least {minimum:g} seconds.")
                if not candidate.sample.auto_save:
                    raise WebSeriesSampleError("Choose a reference verified for speaker and delivery.")
                linked = _save_references(series, [(candidate, review.audio, name or "")],
                                          upload_root=self.audio.GRADIO_CACHE, minimum=minimum,
                                          make_preferred=not audio_only, expected_role=existing, confirmed_names=audio_only)
                if not linked:
                    raise WebSeriesSampleError("That role already has this clip or all three reference slots are filled.")
                message = (f"Saved a clip for {candidate.role}." if audio_only
                           else f"Saved the preferred clip for {candidate.role}.")
                return saved(series, search.prepared, narrator_voice, cast_voice, scope, message)
            except (WebSeriesSampleError, WebToolsError, WebVoiceError, SeriesCastError) as exc:
                return *unchanged, voice_status(str(exc))
            except OSError:
                return *unchanged, voice_status("Could not save this reference.")

        def add_missing_series_samples(search, series, document, audio, language, model_id, narrator_voice, cast_voice,
                                       progress=gr.Progress(), scope=None):
            unchanged = tuple(gr.skip() for _ in save_outputs[:-1])
            try:
                series = _normalize_series_name(series)
                search = current_search(search, document, audio, language, model_id)
                if search.prepared.inputs.document is None:
                    raise WebSeriesSampleError("Review and confirm each inferred role before saving its clips.")
                minimum = reference_minimum_duration(model_id)
                top = [candidate for candidate in search.candidates if candidate.number == 1]
                unlinked, ambiguous = _missing_roles(series, top, minimum)
                needs_clips = {candidate.sample.role_id for candidate in unlinked}
                missing = [item for item in search.candidates if item.sample.role_id in needs_clips
                           and item.sample.auto_save and item.sample.duration >= minimum]
                has_eligible = {item.sample.role_id for item in missing}
                held = [item.role for item in unlinked if item.sample.role_id not in has_eligible]
                with TemporaryDirectory(prefix="audiobook-voice-import-") as directory:
                    staging = Path(directory)
                    if missing:
                        progress(0, desc=f"Extracting {len(missing):,} series reference clips")
                    paths = extract_series_samples(
                        search.prepared.audio, [candidate.sample for candidate in missing], staging, upload_root=upload_root,
                    )
                    clips = [
                        (candidate, path, _library_name(series, candidate.role))
                        for candidate, path in zip(missing, paths, strict=True)
                    ]
                    linked = _save_references(series, clips, upload_root=staging, minimum=minimum)
                count = len(linked)
                message = f"Saved {count} reference {'clip' if count == 1 else 'clips'} to {series}."
                if skipped := len(top) - len(unlinked) - len(ambiguous):
                    message += f" Kept {skipped} existing series {'voice' if skipped == 1 else 'voices'}."
                if ambiguous:
                    message += " Review ambiguous series aliases for " + ", ".join(role.role for role in ambiguous) + "."
                if held:
                    message += " No qualifying clip could be saved for " + ", ".join(held) + "."
                return saved(series, search.prepared, narrator_voice, cast_voice, scope, message)
            except (WebSeriesSampleError, WebToolsError, WebVoiceError, SeriesCastError) as exc:
                return *unchanged, voice_status(str(exc))
            except OSError:
                return *unchanged, voice_status("Could not save the extracted references.")

        def refresh_series_choices():
            try:
                return gr.update(choices=list_series())
            except SeriesCastError:
                _LOG.warning("Could not list editable series casts", exc_info=True)
                return gr.skip()

        browse_options = {**event_options, "concurrency_id": "saved-series-cast", "show_progress": "hidden"}
        self.series.focus(refresh_series_choices, outputs=self.series, **browse_options)
        self.series.input(
            choose_series, self.series, [*saved_cast_outputs, self.candidate, *review_outputs], **browse_options,
        )
        self.saved_role.input(
            review_saved_voice, [self.series, self.saved_role],
            saved_role_outputs, **browse_options,
        )
        saved_clip_inputs = [self.series, self.saved_role, self.saved_clip]
        self.saved_clip.input(play_saved_clip, saved_clip_inputs, clip_outputs, **browse_options)
        self.prefer_clip.click(prefer_saved_clip, saved_clip_inputs, saved_role_outputs, **browse_options)
        gr.on(
            [self.document.change, self.upload.change, self.language.input], reset_source, [self.source_state, *source_inputs],
            [self.source_state, *search_outputs, self.status], show_progress="hidden", **event_options,
        )
        self.model.input(lambda: (*blank_search, voice_status()), outputs=[*search_outputs, self.status], **event_options)
        self.stop.click(stop_series, api_visibility="private", queue=False, show_progress="hidden")
        self.find.click(
            prepare_samples, [self.source_state, book, self.series, *source_inputs, self.model, *analysis_inputs],
            [self.source_state, *search_outputs, self.status, self.find, self.stop], **event_options,
        )
        current_inputs = [self.series, *source_inputs, self.model]
        self.candidate.input(
            review_series_sample, [self.search_state, self.candidate, *current_inputs],
            [*review_outputs, self.status], **event_options,
        )
        selections = [voice_panel.selected, cast_selector]
        if series_scope is not None:
            selections.append(series_scope)
        save_event = self.save.click(
            add_reviewed_series_sample,
            [self.search_state, self.review_state, self.candidate, self.name, self.character_name, *current_inputs, *selections],
            save_outputs, **event_options,
        )
        bulk_event = self.bulk.click(
            add_missing_series_samples, [self.search_state, *current_inputs, *selections], save_outputs, **event_options,
        )
        return save_event, bulk_event
