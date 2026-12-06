"""EPUB and speaker assignment operations for the local browser interface."""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import groupby
import json
from pathlib import Path
import re
import shutil
import tempfile
from threading import Event
from time import monotonic
from urllib.parse import urlsplit
from typing import TYPE_CHECKING

import requests

from tts_audiobook_tool import web_analysis_recovery as recovery
from tts_audiobook_tool.web_analysis_queue import ChunkAnalysisRequest, run_analysis_requests
from tts_audiobook_tool.web_analysis_rate_limit import RequestRateLimiter, retry_after_seconds
from tts_audiobook_tool.web_api_keys import StoredApiKeyError, validate_api_endpoint
from tts_audiobook_tool.app_types import Book, SttConfig
from tts_audiobook_tool.app_types.delivery_cue import DeliveryCue
from tts_audiobook_tool.app_support.JsonSaveUtil import JsonArtifactType, JsonSaveUtil
from tts_audiobook_tool.constants import MAX_WORDS_PER_SEGMENT_DEFAULT
from tts_audiobook_tool.constants_config import PROJECT_DEFAULT_SEGMENTATION_STRATEGY
from tts_audiobook_tool.conversation.llm_session import LlmSession
from tts_audiobook_tool.project_support.project_text_io_util import ProjectTextIOUtil
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.speaker_assign.assign_plan import AssignPlan, PlannedChunk
from tts_audiobook_tool.speaker_assign.attribution import (
    UTTERANCE_TEXT_EXCERPT_CHARS, AttributionsFile, RangeAttribution, UtteranceAttribution,
)
from tts_audiobook_tool.speaker_assign.attribution_prompt_util import ATTRIBUTION_SYSTEM_PROMPT
from tts_audiobook_tool.speaker_assign.attribution_reply_util import AttributionReplyUtil, ParsedReply
from tts_audiobook_tool.speaker_assign.combined_analysis import SYSTEM_PROMPT as COMBINED_ANALYSIS_SYSTEM_PROMPT
from tts_audiobook_tool.speaker_assign.combined_analysis import (
    CHARACTER_VOICE_SYSTEM_INSTRUCTIONS, DELIVERY_ONLY_SYSTEM_PROMPT, PERFORMANCE_CUE_SYSTEM_PROMPT,
    InvalidChunkReplyError, build_prompt, parse_chunk_reply, parse_delivery_reply,
)
from tts_audiobook_tool.speaker_assign.attribution_runner import AttributionRunner, AttributionRunListener
from tts_audiobook_tool.speaker_assign.llm_request_util import LlmRequestResult, LlmRequestUtil, SPEAKER_ASSIGN_LLM_TIMEOUT
from tts_audiobook_tool.speaker_assign.roster import Roster, RosterCharacter, is_current_character_voice_direction
from tts_audiobook_tool.speaker_assign.roster_util import ROSTER_SYSTEM_PROMPT, RosterUtil
from tts_audiobook_tool.speaker_assign.speaker_assign_file_util import SpeakerAssignFileUtil
from tts_audiobook_tool.speaker_assign.speaker_assign_types import NOT_SPEECH, Utterance
from tts_audiobook_tool.speaker_assign.utterance_util import UtteranceUtil
from tts_audiobook_tool.text_ops.epub_extractor import EpubExtractor
from tts_audiobook_tool.web_local_tagger import LOCAL_QWEN_MODEL, LocalQwen, LocalTaggerError

if TYPE_CHECKING:
    from tts_audiobook_tool.web_render import RenderVoice


DEFAULT_OPENAI_MODEL = "gpt-6.1-terra"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_LLM_ENDPOINT = "https://api.openai.com/v1/chat/completions"
# Use the original casting keys so saved assignments also serve as gender defaults.
_GENDER_CAST_KEYS = {
    "female": "OTHER:unidentified female",
    "male": "OTHER:unidentified male",
}
UNIDENTIFIED_SPEAKER_LABELS = {
    role: f"Unidentified {gender}" for gender, role in _GENDER_CAST_KEYS.items()
}
GENDER_DEFAULT_CAST_ROLES = {
    role: f"Default {gender} voice" for gender, role in _GENDER_CAST_KEYS.items()
}
_WEB_ATTRIBUTION_SYSTEM_PROMPT = ATTRIBUTION_SYSTEM_PROMPT + """

Use a named roster character's ID whenever you can identify the speaker. If
the speaker is unnamed or their identity is unresolved and the text indicates
their gender, use exactly "OTHER:unidentified female" or "OTHER:unidentified male"
as appropriate. Use "UNKNOWN" when the evidence is insufficient to identify
the speaker or place them in either group. Use "NOT_SPEECH" for quoted text
that is not spoken dialogue.
"""
_REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})
_FINISH_REASONS = ("stop", "length", "content_filter", "tool_calls", "function_call")
MAX_ANALYSIS_REQUESTS = 20
MAX_LLM_SETTINGS_LENGTH = 64 * 1024
_ANALYSIS_REPLY_RETRIES = 2
_WORKSPACE = tempfile.TemporaryDirectory(prefix="tts-audiobook-web-", ignore_cleanup_errors=True)


class WebBackendError(ValueError):
    """An error whose message can be shown in the browser."""


class WebAnalysisCancelled(WebBackendError):
    """Dialogue analysis stopped before processing the outstanding response."""


def _check_analysis_cancelled(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise WebAnalysisCancelled("Dialogue analysis stopped.")


@dataclass(frozen=True, eq=False)
class BookSession:
    """A book revision with identity-based change tracking in the browser."""

    book: Book
    project_dir: str
    warnings: tuple[str, ...] = ()
    roster: Roster | None = None
    attributions: AttributionsFile = field(default_factory=AttributionsFile)
    attribution_notice: str = ""
    attribution_dir: str | None = None
    project_language: str | None = None
    word_substitutions: dict[str, str] = field(default_factory=dict)
    line_voices: dict[int, RenderVoice] = field(default_factory=dict)
    analysis_recovery_notice: str = ""
    analysis_scope: str | None = None

    @property
    def language_code(self) -> str:
        if self.project_language is not None:
            return self.project_language
        return self.book.segmentation_settings.language_code or "en"

    def summary(self) -> str:
        return (
            f"{len(self.book.sections):,} sections · {len(self.book.phrase_groups):,} lines"
            f" · {len(self.book.dialog_line_indices()):,} dialogue lines"
        )


@dataclass(frozen=True)
class CharacterRow:
    speaker_id: str
    name: str
    line_count: int
    voice_hint: str
    voice_direction: str = ""
    gender: str = "unknown"


def canonical_cast_role(speaker: str) -> str:
    """Normalize the two browser casting groups while preserving other speaker IDs."""
    prefix, separator, name = speaker.partition(":")
    if separator and prefix.strip().casefold() == "other":
        normalized = " ".join(name.casefold().replace("_", " ").split())
        role = f"OTHER:{normalized}"
        if role in GENDER_DEFAULT_CAST_ROLES:
            return role
    return speaker


def character_gender_cast_role(character: RosterCharacter) -> str | None:
    if character.is_narrator or character.id == "NARRATOR":
        return None
    return _GENDER_CAST_KEYS.get(character.gender.strip().casefold())


def import_epub(upload_path: str, *, language_code: str = "en") -> BookSession:
    path = Path(upload_path or "")
    if path.suffix.lower() != ".epub" or not path.is_file():
        raise WebBackendError("Choose an EPUB file to import.")
    language_code = language_code.strip() or "en"

    try:
        imported = EpubExtractor.import_epub(
            str(path), MAX_WORDS_PER_SEGMENT_DEFAULT, PROJECT_DEFAULT_SEGMENTATION_STRATEGY,
            language_code, dialog_segmentation=True,
        )
    except Exception:
        raise WebBackendError("The EPUB could not be read. Check that the file opens in an EPUB reader.") from None
    if not imported.phrase_groups:
        raise WebBackendError("The EPUB contains no readable text.")

    book = ProjectTextIOUtil.make_import_book(
        imported.phrase_groups, PROJECT_DEFAULT_SEGMENTATION_STRATEGY, MAX_WORDS_PER_SEGMENT_DEFAULT,
        language_code, dialog_segmentation=True, title=imported.book_title.strip() or path.stem,
        text_source_kind="epub", section_start_indices=imported.section_start_indices,
        section_titles=[chapter.title for chapter in imported.chapters],
    )
    return new_book_session(book, warnings=tuple(imported.significant_warnings))


def new_book_session(
        book: Book,
        *,
        project_dir: str | None = None,
        warnings: tuple[str, ...] = (),
        roster: Roster | None = None,
        attributions: AttributionsFile | None = None,
        project_language: str | None = None,
        word_substitutions: dict[str, str] | None = None,
        line_voices: dict[int, RenderVoice] | None = None,
) -> BookSession:
    """Create an isolated analysis workspace, optionally opening a saved book."""
    workspace = tempfile.mkdtemp(dir=_WORKSPACE.name)
    loaded = attributions if attributions is not None else AttributionsFile()
    session = BookSession(
        book=book,
        project_dir=project_dir or workspace,
        warnings=warnings,
        roster=roster,
        attributions=loaded,
        attribution_dir=workspace,
        analysis_scope=project_dir,
        project_language=project_language,
        word_substitutions=dict(word_substitutions or {}),
        line_voices=dict(line_voices or {}),
    )
    if recovery.recovery_root().is_dir():
        book_id = recovery.book_key(book, project_dir)
        seed = recovery.baseline_key(roster or Roster(()), loaded)
        notice = recovery.available_notice(recovery.checkpoint_dir(book_id, seed))
        if notice:
            session = replace(session, analysis_recovery_notice=notice)
    if loaded.ranges and SpeakerAssignFileUtil.save_attributions_file(workspace, loaded):
        close_book_session(session)
        raise WebBackendError("Saved dialogue assignments could not be copied into the session workspace.")
    return session


def close_book_session(session: BookSession | None) -> None:
    """Clear the temporary workspace for a book owned by this process."""
    if session is None:
        return
    project_dir = Path(session.attribution_dir or session.project_dir)
    if project_dir.resolve().parent == Path(_WORKSPACE.name).resolve():
        shutil.rmtree(project_dir, ignore_errors=True)


def character_rows(session: BookSession) -> list[CharacterRow]:
    roster = session.roster
    narrator = roster.narrator if roster else None
    narrator_id = narrator.id if narrator else "NARRATOR"
    characters = roster.characters if roster else ()
    counts = Counter(session.attributions.speaker_of_each_line(session.book).values())
    lines_for_other_characters = sum(counts[character.id] for character in characters if character.id != narrator_id)
    narrator_hint = narrator.voice_hint if narrator else ""
    if not narrator_hint and roster is not None:
        narrator_hint = roster.narration.voice_hint

    return [
        CharacterRow(
            narrator_id,
            narrator.name if narrator else "Narrator",
            len(session.book.phrase_groups) - lines_for_other_characters,
            narrator_hint,
            voice_direction=narrator.voice_direction if narrator else "",
            gender=narrator.gender if narrator else "unknown",
        ),
        *(
            CharacterRow(
                character.id, character.name, counts[character.id], character.voice_hint,
                voice_direction=character.voice_direction, gender=character.gender,
            )
            for character in characters if not character.is_narrator and character.id != narrator_id
        ),
    ]


def book_cast_problem(
    session: BookSession, *, first_line: int = 1, last_line: int | None = None,
) -> str | None:
    """Check unattributed dialogue in an inclusive, one-based render range."""
    if session.roster is None:
        return None
    groups = session.book.phrase_groups
    last_line = len(groups) if last_line is None else last_line
    if type(first_line) is not int or type(last_line) is not int or not 1 <= first_line <= last_line <= len(groups):
        return None

    speakers = session.attributions.speaker_of_each_line(session.book)
    if any(
        groups[index].is_dialog and index not in speakers
        and not (groups[index].voice_index > 0 and groups[index].voice_index in session.line_voices)
        for index in range(first_line - 1, last_line)
    ):
        return "Run Analyze book for the selected lines before generating audio."
    return None


def _analysis_origin(
        session: BookSession, roster: Roster, attributions: AttributionsFile, previous: object, *,
        model: str, effort: str, endpoint: str, settings_json: str, local_thinking: str | None,
        performance_cues: bool, character_voices: bool,
) -> dict[str, str]:
    if local_thinking is not None:
        provider = ("ollama", LOCAL_QWEN_MODEL, local_thinking)
    else:
        if len(settings_json) > MAX_LLM_SETTINGS_LENGTH:
            raise WebBackendError("The additional request parameters are too large.")
        try:
            extra_params = json.loads(settings_json.strip() or "{}")
        except ValueError:
            extra_params = settings_json
        except RecursionError:
            raise WebBackendError("The additional request parameters are nested too deeply.") from None
        provider = ("remote", model.strip(), (endpoint or "").strip(), effort.strip(), extra_params)
    book_id = recovery.book_key(session.book, session.analysis_scope)
    config = recovery.settings_key(provider, performance_cues, character_voices)
    # Manual edits discard this marker and become the starting point for their own checkpoint.
    if (isinstance(previous, dict) and previous.get("book") == book_id and previous.get("config") == config
            and isinstance(previous.get("baseline"), str) and re.fullmatch(r"[0-9a-f]{64}", previous["baseline"])):
        baseline = previous["baseline"]
    else:
        baseline = recovery.baseline_key(roster, attributions)
    return {"book": book_id, "config": config, "baseline": baseline}


def restore_session_analysis(
        session: BookSession, *, model: str = DEFAULT_OPENAI_MODEL, effort: str = DEFAULT_REASONING_EFFORT,
        endpoint: str = DEFAULT_LLM_ENDPOINT, settings_json: str = "", local_thinking: str | None = None,
        performance_cues: bool = False, character_voices: bool = False, origin: object = None,
) -> BookSession:
    """Open the latest matching committed result without starting or resubmitting any work."""
    if session.attribution_dir is None or not recovery.recovery_root().is_dir():
        return session
    expected = _analysis_origin(
        session, session.roster or Roster(()), session.attributions, origin, model=model, effort=effort,
        endpoint=endpoint, settings_json=settings_json, local_thinking=local_thinking,
        performance_cues=performance_cues, character_voices=character_voices,
    )
    directory = recovery.checkpoint_dir(expected["book"], expected["baseline"])
    backup = recovery.existing_checkpoint(directory, expected["config"])
    if backup is None:
        return session
    # The job can continue writing after the browser reconnects. Read one atomic version
    # and install that same version of both the roster and the quote labels in this workspace.
    roster, attributions, marker = _read_analysis_checkpoint(session, backup)
    if marker != expected:
        raise WebBackendError("The dialogue checkpoint does not match the saved session.")
    checkpoint = Path(SpeakerAssignFileUtil.attributions_path(session.attribution_dir))
    _save_analysis_checkpoint(checkpoint, roster, attributions, origin=expected)
    notice = session.attribution_notice
    if attributions != session.attributions or roster != session.roster:
        notice = f"Restored dialogue analysis from {_count_label(len(attributions.ranges), 'saved chunk range')}."
    return replace(session, roster=roster, attributions=attributions, attribution_notice=notice, analysis_recovery_notice="")


def analyze_book_dialogue(
        session: BookSession,
        api_key: str,
        model: str = DEFAULT_OPENAI_MODEL,
        *,
        effort: str = DEFAULT_REASONING_EFFORT,
        endpoint: str = DEFAULT_LLM_ENDPOINT,
        settings_json: str = "",
        local_tagger: LocalQwen | None = None,
        performance_cues: bool = False,
        character_voices: bool = False,
        request_concurrency: int = 1,
        on_log: Callable[[str], None] | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
        on_work_progress: Callable[[int, int], None] | None = None,
        cancel_event: Event | None = None,
) -> BookSession:
    """Report overall chunk progress and the requested work completed during this run."""
    _check_analysis_cancelled(cancel_event)
    if type(request_concurrency) is not int or not 1 <= request_concurrency <= MAX_ANALYSIS_REQUESTS:
        raise WebBackendError(f"Choose between 1 and {MAX_ANALYSIS_REQUESTS} concurrent analysis requests.")
    log = on_log if on_log is not None else lambda _message: None
    directory = session.attribution_dir or session.project_dir
    checkpoint = Path(SpeakerAssignFileUtil.attributions_path(directory))
    roster, attributions, previous = _read_analysis_checkpoint(session, checkpoint)
    durable = nullcontext(None)
    origin = None
    if session.attribution_dir is not None:
        origin = _analysis_origin(
            session, roster, attributions, previous, model=model, effort=effort, endpoint=endpoint,
            settings_json=settings_json, local_thinking=local_tagger.thinking if local_tagger is not None else None,
            performance_cues=performance_cues, character_voices=character_voices,
        )
        durable = recovery.locked_checkpoint(
            recovery.checkpoint_dir(origin["book"], origin["baseline"]), origin["config"],
        )

    try:
        with durable as backup:
            _check_analysis_cancelled(cancel_event)
            if backup is not None and backup.exists():
                roster, attributions, stored_origin = _read_analysis_checkpoint(session, backup)
                if stored_origin != origin:
                    raise WebBackendError("The saved dialogue recovery file does not match this book and its settings.")
                recovery.copy_checkpoint(backup, checkpoint)
                log(f"Restored dialogue checkpoint with {len(attributions.ranges):,} saved chunk ranges.\n")

            def save(roster: Roster, attributions: AttributionsFile) -> None:
                _check_analysis_cancelled(cancel_event)
                if backup is None:
                    _save_analysis_checkpoint(checkpoint, roster, attributions)
                else:
                    _save_analysis_checkpoint(backup, roster, attributions, origin=origin)
                    recovery.copy_checkpoint(backup, checkpoint)

            return _analyze_chunks(
                session, roster, attributions, save, api_key, model, effort, endpoint, settings_json,
                local_tagger, performance_cues, character_voices, log, on_progress, on_work_progress, request_concurrency,
                cancel_event,
            )
    except recovery.AnalysisRecoveryError as error:
        raise WebBackendError(str(error)) from None


def _request_chunk_analysis(
        request: ChunkAnalysisRequest, prompt: str, roster: Roster, character_voices: bool,
        send: Callable[[str, str], LlmRequestResult], log: Callable[[str], None],
        report_retry: Callable[[str], None] | None,
        cancel_event: Event | None = None,
) -> tuple[Roster, ParsedReply, LlmRequestResult]:
    if request.delivery_only:
        system_prompt = DELIVERY_ONLY_SYSTEM_PROMPT
        reminder = "Return a JSON object with delivery keyed by the marked quote IDs."
    else:
        system_prompt = PERFORMANCE_CUE_SYSTEM_PROMPT if request.cues else COMBINED_ANALYSIS_SYSTEM_PROMPT
        if character_voices:
            system_prompt += CHARACTER_VOICE_SYSTEM_INSTRUCTIONS
        reminder = "Include exactly the quote IDs needing speaker labels in speakers and use valid speaker IDs."
    attempt_prompt = system_prompt
    for attempt in range(_ANALYSIS_REPLY_RETRIES + 1):
        _check_analysis_cancelled(cancel_event)
        reply = send(attempt_prompt, prompt)
        _check_analysis_cancelled(cancel_event)
        if reply.cancelled:
            raise WebAnalysisCancelled("Dialogue analysis stopped.")
        if reply.error is not None:
            raise WebBackendError(_request_error_message(reply.error))
        if reply.hit_output_limit:
            raise WebBackendError("The model reached its output limit. Try lower reasoning effort or a higher output limit.")
        try:
            if request.delivery_only:
                return roster, parse_delivery_reply(reply.reply, request.cues), reply
            updated, parsed = parse_chunk_reply(
                reply.reply, roster, request.speakers, cue_requests=request.cues,
                voice_requests=request.voices, character_voices=character_voices,
            )
            return updated, parsed, reply
        except (ValueError, RecursionError) as error:
            _check_analysis_cancelled(cancel_event)
            if isinstance(error, InvalidChunkReplyError):
                reason = str(error)
            elif isinstance(error, json.JSONDecodeError):
                reason = "The reply could not be parsed as JSON."
            else:
                reason = "The reply did not match the expected analysis format."
            if attempt == _ANALYSIS_REPLY_RETRIES:
                raise InvalidChunkReplyError(reason) from None
            if report_retry is not None:
                report_retry(f"{request.location} · retry {attempt + 1}/{_ANALYSIS_REPLY_RETRIES} after invalid reply")
            log(f"{request.label} {reason} Retrying ({attempt + 1}/{_ANALYSIS_REPLY_RETRIES}).\n")
            attempt_prompt = f"{system_prompt}\n\nRetry reminder: {reason} Return one valid JSON object. {reminder}"


def _analyze_chunks(
        session: BookSession, roster: Roster, attributions: AttributionsFile,
        save: Callable[[Roster, AttributionsFile], None], api_key: str, model: str, effort: str,
        endpoint: str, settings_json: str, local_tagger: LocalQwen | None, performance_cues: bool,
        character_voices: bool, log: Callable[[str], None],
        on_progress: Callable[[int, int, str], None] | None,
        on_work_progress: Callable[[int, int], None] | None, request_concurrency: int,
        cancel_event: Event | None = None,
) -> BookSession:
    book = session.book
    plan = AssignPlan.make(book, attributions)
    total = len(plan.chunks)
    if not total:
        raise WebBackendError("This book has no dialogue lines to analyze.")
    effective = attributions.by_first_line(book)
    prior_speakers = {line: utterance.speaker for line, utterance in effective.items()}
    effective_by_line = {line: stored for stored in effective.values() for line in stored.lines}
    utterances_by_chunk = {
        chunk.number: UtteranceUtil.find_utterances(book, chunk.start, chunk.end) for chunk in plan.chunks
    }
    speakers_by_chunk = {
        number: {
            quote_id for quote_id, utterance in enumerate(utterances, 1)
            if any(line not in effective_by_line for line in utterance.lines)
        }
        for number, utterances in utterances_by_chunk.items()
    }
    cues_by_chunk: dict[int, set[int]] = {}
    if performance_cues:
        whole_quotes = {
            utterance.lines for utterance in UtteranceUtil.find_utterances(book, 0, len(book.flat_phrase_groups))
        }
        cues_by_chunk = {
            number: {
                quote_id for quote_id, utterance in enumerate(utterances, 1)
                if utterance.lines in whole_quotes and _needs_delivery(utterance, effective_by_line)
            }
            for number, utterances in utterances_by_chunk.items()
        }
    voices_by_chunk = _character_voice_requests(roster, utterances_by_chunk, effective_by_line) if character_voices else {}
    stages = {
        chunk.number: (speakers_by_chunk[chunk.number], cues_by_chunk.get(chunk.number, set()),
                       voices_by_chunk.get(chunk.number, set()))
        for chunk in plan.chunks
    }
    pending_chunks = sum(bool(speakers or cues or voices) for speakers, cues, voices in stages.values())
    # A single fresh chunk gets both kinds of analysis in one request. One remaining
    # cue-only chunk from an interrupted parallel run still uses the delivery contract.
    split = (local_tagger is None and request_concurrency > 1 and any(cues_by_chunk.values())
             and (pending_chunks > 1 or not any(s or v for s, _, v in stages.values())))
    slots = request_concurrency if split else 1
    work_by_chunk = {
        number: (len(speakers) + len(cues) if split else len(speakers | cues)) + len(voices)
        for number, (speakers, cues, voices) in stages.items()
    }
    complete = total - pending_chunks
    completed_work = 0
    total_work = sum(work_by_chunk.values())

    def progress(detail: str) -> None:
        _check_analysis_cancelled(cancel_event)
        if on_work_progress is not None:
            on_work_progress(completed_work, total_work)
        if on_progress is not None:
            on_progress(complete, total, detail)

    if complete:
        progress(f"Reusing saved analysis for {_count_label(complete, 'chunk')}.")
    else:
        progress("Starting dialogue analysis.")
    log(f"Analyzing {total:,} dialogue chunks.\n")
    ordered, ready_cues = deque(), deque()
    deferred_cues = {}
    for chunk in plan.chunks:
        speakers, cues, voices = stages[chunk.number]
        if not (speakers or cues or voices):
            quotes = _count_label(len(utterances_by_chunk[chunk.number]), "quote")
            saved = "analysis" if performance_cues else "speaker labels"
            log(f"Chunk {chunk.number:,}/{total:,} reused saved {saved} for {quotes}.\n")
        elif split and not (speakers or voices):
            ready_cues.append(ChunkAnalysisRequest(chunk, total, cues=cues, delivery_only=True))
        elif split:
            ordered.append(ChunkAnalysisRequest(chunk, total, speakers=speakers, voices=voices))
            if cues:
                deferred_cues[chunk.number] = cues
        else:
            ordered.append(ChunkAnalysisRequest(chunk, total, speakers, cues, voices))

    limiter = RequestRateLimiter() if split else None
    if split:
        log(f"Using up to {slots} concurrent remote requests. Speaker identification runs in book order "
            "and delivery cues start as each chunk's speakers become available.\n")
    analysis_model = LOCAL_QWEN_MODEL if local_tagger is not None else model.strip()
    prefs = None

    def send(system_prompt: str, prompt: str) -> LlmRequestResult:
        _check_analysis_cancelled(cancel_event)
        if local_tagger is not None:
            return local_tagger.send(system_prompt, prompt)

        def submit() -> LlmRequestResult:
            _check_analysis_cancelled(cancel_event)
            llm = _make_session(prefs, api_key, system_prompt)
            if cancel_event is None:
                return _send(llm, prompt)
            return LlmRequestUtil.send_cancellable(
                llm, prompt, lambda: int(cancel_event.is_set()), defer_until_streaming=False,
            )
        return limiter.send(submit, on_log=log, cancel_event=cancel_event) if limiter is not None else submit()

    def prepare(request: ChunkAnalysisRequest):
        nonlocal api_key, prefs
        # Validation stays lazy so a fully cached run needs no credentials.
        if local_tagger is None and prefs is None:
            try:
                api_key, prefs = _request_settings(api_key, model, effort, endpoint, settings_json)
            except WebBackendError as error:
                def invalid_settings(message=str(error)):
                    raise WebBackendError(message)
                return invalid_settings
        utterances = utterances_by_chunk[request.chunk.number]
        saved_speakers = {
            number: next(iter(speakers))
            for number, quote in enumerate(utterances, 1) if number not in request.speakers
            if len(speakers := {effective_by_line[line].speaker for line in quote.lines}) == 1
        }
        prompt = build_prompt(
            book, request.chunk, roster, prior_speakers, saved_speakers, speaker_requests=request.speakers,
            cue_requests=request.cues, voice_requests=request.voices,
        )
        parts = []
        if request.speakers:
            parts.append(f"speakers for {_count_label(len(request.speakers), 'quote')}")
        if request.cues:
            parts.append(f"delivery cues for {_count_label(len(request.cues), 'quote')}")
        if request.voices:
            parts.append(f"voice directions for {_count_label(len(request.voices), 'character')}")
        description = " and ".join(parts)
        progress(f"{request.location} · requesting {description}")
        log(f"{request.label} requesting {description} ({request.line_range}).\n")
        return partial(_request_chunk_analysis, request, prompt, roster, character_voices, send, log,
                       None if split else progress, cancel_event)

    issue = ""
    cancelled = False
    skipped_chunks: list[PlannedChunk] = []
    missing_voice_chunks = set()

    def collect(request: ChunkAnalysisRequest, result) -> None:
        nonlocal roster, attributions, complete, completed_work, issue, cancelled
        if cancelled or (cancel_event is not None and cancel_event.is_set()):
            return
        chunk = request.chunk
        utterances = utterances_by_chunk[chunk.number]
        try:
            reply_roster, parsed, reply = result()
            # Cue workers read a snapshot. A speaker request may have added new
            # characters while they were running. Only the cast lane can change it.
            next_roster = roster if request.delivery_only else reply_roster
            next_attributions, new_utterances = attributions, []
            if request.speakers or request.cues:
                added = AttributionReplyUtil.make_range_attribution(
                    book, chunk.start, chunk.end, utterances, parsed, llm={"model": analysis_model},
                )
                next_attributions, new_utterances = _merge_chunk_analysis(
                    book, attributions, added, request.speakers, effective_by_line,
                )
            if next_roster != roster or next_attributions != attributions:
                save(next_roster, next_attributions)
        except WebAnalysisCancelled:
            cancelled = True
            return
        except InvalidChunkReplyError as error:
            skipped_chunks.append(chunk)
            attempts = _ANALYSIS_REPLY_RETRIES + 1
            progress(f"{request.location} · skipped after {attempts} invalid replies")
            log(f"{request.label} skipped ({request.line_range}) after {attempts} invalid replies. {error}\n")
            return
        except (LocalTaggerError, WebBackendError) as error:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                return
            issue = issue or str(error)
            progress(f"{request.location} · stopped")
            log(f"{request.label} stopped. {error} Run Analyze book to retry this chunk.\n")
            return

        expected_voices = request.voices | (next_roster.ids - roster.ids) if character_voices else set()
        added_voices = sum(
            is_current_character_voice_direction(entry.voice_direction)
            for entry in next_roster.characters if entry.id in expected_voices
        )
        missing_voices = len(expected_voices) - added_voices
        if missing_voices:
            missing_voice_chunks.add(chunk.number)
        roster, attributions = next_roster, next_attributions
        for quote in new_utterances:
            prior_speakers[quote.first_line] = quote.speaker
            for line in quote.lines:
                effective_by_line[line] = quote

        # Quotes newly classified as NOT_SPEECH, or crossing an existing manual
        # assignment, must not acquire either a cue or an assessed-plain marker.
        deferred = deferred_cues.pop(chunk.number, set())
        eligible = {number for number in deferred if _needs_delivery(utterances[number - 1], effective_by_line)}
        if eligible:
            ready_cues.append(ChunkAnalysisRequest(chunk, total, cues=eligible, delivery_only=True))
        if split:
            completed_work += (len(request.speakers) + len(request.cues) + max(0, len(request.voices) - missing_voices)
                               + len(deferred) - len(eligible))
        elif not missing_voices:
            completed_work += work_by_chunk[chunk.number]
        if missing_voices:
            progress(f"{request.location} · missing {_count_label(missing_voices, 'character voice direction')}")
        elif eligible:
            progress(f"{request.location} · speakers saved, delivery cues pending")
        elif chunk.number not in missing_voice_chunks:
            complete += 1
            progress(f"{request.location} · complete")
            if limiter is not None:
                elapsed = monotonic() - started
                finished = complete - (total - pending_chunks)
                log(f"Finished {finished:,} of {pending_chunks:,} remaining chunks in {elapsed:.1f}s "
                    f"({elapsed / finished:.1f}s/chunk). Peak {limiter.peak_in_flight} simultaneous requests.\n")
        else:
            progress(f"{request.location} · delivery saved, character voice direction pending")

        usage = ""
        if reply.input_tokens is not None and reply.output_tokens is not None:
            usage = f" {reply.input_tokens:,} input / {reply.output_tokens:,} output tokens."
        saved_parts = []
        if request.speakers:
            saved_parts.append(_count_label(len(request.speakers), "speaker label"))
        if request.cues:
            saved_parts.append(_count_label(sum(bool(cue) for cue in parsed.delivery.values()), "delivery cue"))
        if added_voices:
            saved_parts.append(_count_label(added_voices, "character voice direction"))
        if saved_parts:
            log(f"{request.label} saved {' and '.join(saved_parts)} in {reply.elapsed:.1f}s.{usage}\n")
        if missing_voices:
            log(f"{request.label} did not receive {_count_label(missing_voices, 'usable character voice direction')}.\n")

    started = monotonic()
    run_analysis_requests(
        ordered, ready_cues, slots, prepare, collect,
        lambda: cancelled or bool(issue) or (cancel_event is not None and cancel_event.is_set()),
    )
    _check_analysis_cancelled(cancel_event)
    if cancelled:
        raise WebAnalysisCancelled("Dialogue analysis stopped.")
    if limiter is not None:
        elapsed = monotonic() - started
        newly_complete = complete - (total - pending_chunks)
        log(f"Parallel analysis finished {newly_complete:,} of {pending_chunks:,} pending chunks in {elapsed:.1f}s. "
            f"Peak {limiter.peak_in_flight} concurrent HTTP requests, {limiter.requests_sent} sent.\n")
    skipped_chunks.sort(key=lambda chunk: chunk.number)

    if issue and not attributions.ranges and not skipped_chunks:
        raise WebBackendError(issue)
    notice = f"{complete:,} of {total:,} dialogue chunks complete."
    if skipped_chunks:
        chunks = "chunk" if len(skipped_chunks) == 1 else "chunks"
        locations = ", ".join(
            f"{chunk.number:,} (lines {chunk.start + 1:,}–{chunk.end:,})" for chunk in skipped_chunks
        )
        notice += f" Skipped {chunks} {locations} after invalid replies."
    remaining_voices = sum(
        not is_current_character_voice_direction(entry.voice_direction) for entry in roster.characters
    ) if character_voices else 0
    if remaining_voices:
        notice += f" Missing {_count_label(remaining_voices, 'character voice direction')}."
    if issue:
        notice += f" {issue}"
    if skipped_chunks:
        notice += " Run Analyze book to retry incomplete chunks."
    elif issue or remaining_voices:
        notice += " Run Analyze book to continue."
    log(notice + "\n")
    return replace(session, roster=roster, attributions=attributions, attribution_notice=notice, analysis_recovery_notice="")


def _character_voice_requests(
        roster: Roster, utterances_by_chunk: dict[int, list[Utterance]],
        saved_by_line: dict[int, UtteranceAttribution],
) -> dict[int, set[str]]:
    """Request each missing direction once, where its saved dialogue first appears."""
    remaining = {entry.id for entry in roster.characters if not is_current_character_voice_direction(entry.voice_direction)}
    redirects = {old_id: entry.id for entry in roster.characters for old_id in entry.merged_ids}
    requests_by_chunk = {}
    for number, utterances in utterances_by_chunk.items():
        if not remaining:
            break
        speakers = {
            redirects.get(saved_by_line[line].speaker, saved_by_line[line].speaker)
            for utterance in utterances for line in utterance.lines if line in saved_by_line
        }
        requested = remaining & speakers
        if requested:
            requests_by_chunk[number] = requested
            remaining.difference_update(requested)
    if remaining:
        # A roster can include characters whose dialogue was edited or removed.
        # Their roster descriptions still supply evidence in this bounded request.
        requests_by_chunk.setdefault(next(iter(utterances_by_chunk)), set()).update(remaining)
    return requests_by_chunk


def _needs_delivery(utterance: Utterance, saved_by_line: dict[int, UtteranceAttribution]) -> bool:
    """Only attach delivery where the entire quote has a single exact identity."""
    first = saved_by_line.get(utterance.first_line)
    if first is None:
        return all(line not in saved_by_line for line in utterance.lines)
    return (
        first.lines == utterance.lines and first.delivery is None and first.speaker != NOT_SPEECH
        and all(saved_by_line.get(line) is first for line in utterance.lines)
    )


def _merge_chunk_analysis(
        book: Book,
        attributions: AttributionsFile,
        candidate: RangeAttribution,
        requested: set[int],
        saved_by_line: dict[int, UtteranceAttribution],
) -> tuple[AttributionsFile, list[UtteranceAttribution]]:
    """Enrich effective saved quotes in place and add labels for uncovered lines."""
    delivery_by_line: dict[int, DeliveryCue] = {}
    new_utterances: list[UtteranceAttribution] = []
    for number, utterance in enumerate(candidate.utterances, 1):
        if number not in requested:
            if utterance.delivery is not None:
                delivery_by_line[utterance.first_line] = utterance.delivery
            continue
        for assigned, members in groupby(utterance.lines, key=saved_by_line.__contains__):
            if assigned:
                continue
            lines = tuple(members)
            if lines == utterance.lines:
                new_utterances.append(utterance)
            else:
                text = UtteranceUtil.range_text(book, lines[0], lines[-1] + 1).strip()
                new_utterances.append(replace(
                    utterance, lines=lines, text=text[:UTTERANCE_TEXT_EXCERPT_CHARS], delivery=None,
                ))

    ranges = list(attributions.ranges)
    for index in range(len(ranges) - 1, -1, -1):
        if not delivery_by_line:
            break
        saved = ranges[index]
        updated = tuple(
            replace(utterance, delivery=delivery_by_line.pop(utterance.first_line))
            if utterance.first_line in delivery_by_line and saved_by_line[utterance.first_line] is utterance
            else utterance
            for utterance in saved.utterances
        )
        if updated != saved.utterances:
            ranges[index] = replace(saved, utterances=updated)

    if new_utterances:
        for index, saved in enumerate(ranges):
            if saved.key == candidate.key:
                updated = tuple(sorted((*saved.utterances, *new_utterances), key=lambda quote: quote.first_line))
                ranges[index] = replace(saved, utterances=updated)
                break
        else:
            ranges.append(replace(candidate, utterances=tuple(new_utterances)))
    return AttributionsFile(tuple(ranges)), new_utterances


def _count_label(count: int, singular: str) -> str:
    return f"{count:,} {singular}{'' if count == 1 else 's'}"


def _load_analysis_checkpoint(session: BookSession, checkpoint: Path) -> tuple[Roster, AttributionsFile]:
    roster, attributions, _ = _read_analysis_checkpoint(session, checkpoint)
    return roster, attributions


def _read_analysis_checkpoint(session: BookSession, checkpoint: Path) -> tuple[Roster, AttributionsFile, object]:
    roster = session.roster or Roster(())
    try:
        value = json.loads(checkpoint.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return roster, AttributionsFile(tuple(session.attributions.valid_ranges(session.book))), None
    except (OSError, ValueError):
        raise WebBackendError("Saved dialogue assignments could not be read.") from None
    try:
        if not isinstance(value, dict):
            raise ValueError
        saved = AttributionsFile(tuple(AttributionsFile.from_dict(value).valid_ranges(session.book)))
        if "combined_roster" in value:
            roster = Roster.from_dict(value["combined_roster"])
    except ValueError:
        raise WebBackendError("Saved dialogue assignments could not be read.") from None
    return roster, saved, value.get("analysis_recovery")


def _save_analysis_checkpoint(
        checkpoint: Path, roster: Roster, attributions: AttributionsFile, *, origin: dict[str, str] | None = None,
) -> None:
    """Store roster and quote labels in one write, using the canonical attribution file."""
    try:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise WebBackendError("Dialogue analysis progress could not be saved.") from None
    def payload():
        value = {**attributions.to_dict(), "combined_roster": roster.to_dict()}
        if origin is not None:
            value["analysis_recovery"] = origin
        return value

    if JsonSaveUtil.save(JsonArtifactType.SPEAKER_ATTRIBUTIONS, checkpoint, payload):
        raise WebBackendError("Dialogue analysis progress could not be saved.")


def identify_characters(
        session: BookSession,
        api_key: str,
        model: str = DEFAULT_OPENAI_MODEL,
        *,
        effort: str = DEFAULT_REASONING_EFFORT,
        endpoint: str = DEFAULT_LLM_ENDPOINT,
        settings_json: str = "",
) -> BookSession:
    api_key, prefs = _request_settings(api_key, model, effort, endpoint, settings_json)
    if not session.book.dialog_line_indices():
        raise WebBackendError("This book has no dialogue lines to identify.")

    llm = _make_session(prefs, api_key, ROSTER_SYSTEM_PROMPT)
    result = _send(llm, RosterUtil.build_message(session.book))
    if result.error is not None:
        raise WebBackendError(_request_error_message(result.error))
    if result.hit_output_limit:
        raise WebBackendError("The model reached its output limit. Try lower reasoning effort or a shorter book.")
    try:
        roster = RosterUtil.normalize_roster(AttributionReplyUtil.extract_json(result.reply)).roster
    except ValueError:
        raise WebBackendError("The model did not return a readable character roster. Try again.") from None
    if SpeakerAssignFileUtil.delete_attributions_file(session.attribution_dir or session.project_dir):
        raise WebBackendError("The previous dialogue assignments could not be cleared from the session workspace.")
    return replace(session, roster=roster, attributions=AttributionsFile(), attribution_notice="")


def attribute_dialog(
        session: BookSession,
        api_key: str,
        model: str = DEFAULT_OPENAI_MODEL,
        *,
        effort: str = DEFAULT_REASONING_EFFORT,
        endpoint: str = DEFAULT_LLM_ENDPOINT,
        settings_json: str = "",
        on_progress: Callable[[int, int], None] | None = None,
) -> BookSession:
    if session.roster is None:
        raise WebBackendError("Identify the characters before attributing dialogue.")
    api_key, prefs = _request_settings(api_key, model, effort, endpoint, settings_json)

    attribution_dir = session.attribution_dir or session.project_dir
    attributions = _read_attributions(attribution_dir)
    plan = AssignPlan.make(session.book, attributions)
    progress = _ProgressReporter(on_progress, plan)
    progress.report()
    last_request: LlmRequestResult | None = None

    def send(llm: LlmSession, prompt: str) -> LlmRequestResult:
        nonlocal last_request
        last_request = _send(llm, prompt)
        return last_request

    runner = AttributionRunner(
        book=session.book,
        roster=session.roster,
        attributions=attributions,
        project_dir=attribution_dir,
        prefs=prefs,
        make_session=lambda: _make_session(prefs, api_key, _WEB_ATTRIBUTION_SYSTEM_PROMPT),
        send=send,
        listener=progress,
    )
    result = runner.run()
    saved_attributions = _read_attributions(attribution_dir)
    complete = AssignPlan.make(session.book, saved_attributions).done_count
    total = len(plan.chunks)
    if complete < total:
        if last_request is not None and last_request.error is not None:
            notice = _request_error_message(last_request.error)
        elif last_request is not None and last_request.hit_output_limit:
            notice = "OpenAI reached its output limit. Try lower reasoning effort."
        elif result.error or result.failures:
            notice = "One or more dialogue batches could not be completed. Check the model and reasoning effort and retry."
        else:
            notice = "Some dialogue remains to be attributed. Run attribution again to continue."
        if not complete:
            raise WebBackendError(notice)
        notice = f"{complete:,} of {total:,} dialogue batches complete. {notice}"
    else:
        notice = f"{complete:,} dialogue batches complete."
    return replace(session, attributions=saved_attributions, attribution_notice=notice)


class _ProgressReporter(AttributionRunListener):
    def __init__(self, callback: Callable[[int, int], None] | None, plan: AssignPlan) -> None:
        self.callback = callback
        self.completed = plan.done_count
        self.total = len(plan.chunks)

    def report(self) -> None:
        if self.callback is not None:
            self.callback(self.completed, self.total)

    def chunk_saved(self, chunk: PlannedChunk, attribution: RangeAttribution, elapsed: float) -> None:
        self.completed += 1
        self.report()


def _read_attributions(project_dir: str) -> AttributionsFile:
    saved = SpeakerAssignFileUtil.load_attributions_file(project_dir)
    if isinstance(saved, str):
        raise WebBackendError("Dialogue assignments could not be read from the session workspace.")
    return saved


def _request_settings(api_key: str, model: str, effort: str, endpoint: str, settings_json: str) -> tuple[str, Prefs]:
    api_key = api_key.strip()
    try:
        endpoint = validate_api_endpoint(endpoint, key=api_key)
    except StoredApiKeyError as error:
        raise WebBackendError(str(error)) from None

    if (urlsplit(endpoint).hostname == "api.openai.com" or api_key) and not re.fullmatch(r"[A-Za-z0-9._~+/=-]+", api_key):
        raise WebBackendError("Paste a valid OpenAI API key.")
    model = model.strip()
    if not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,200}", model) or (api_key and api_key in model):
        raise WebBackendError("Enter a model ID.")
    effort = effort.strip()
    if effort and effort not in _REASONING_EFFORTS:
        raise WebBackendError("Choose a supported reasoning effort.")
    try:
        if len(settings_json) > MAX_LLM_SETTINGS_LENGTH:
            raise ValueError
        extra_params = json.loads(settings_json.strip() or "{}")
        if not isinstance(extra_params, dict):
            raise ValueError
        has_key = api_key and api_key in json.dumps(extra_params, ensure_ascii=False)
    except (ValueError, RecursionError):
        raise WebBackendError("Enter additional request parameters as a JSON object.") from None
    if has_key:
        raise WebBackendError("Remove the API key from the additional request parameters.")
    if extra_params.keys() & {"messages", "model", "store", "stream"}:
        raise WebBackendError("The app sets messages, model, store and stream for character analysis.")
    if effort:
        extra_params.setdefault("reasoning_effort", effort)
    return api_key, Prefs(
        # LLM requests only use the remote settings. Skip the local speech hardware probe.
        stt_config=SttConfig.CPU_INT8FLOAT32,
        llm_url=endpoint,
        llm_model=model,
        llm_speaker_assign_extra_params=extra_params,
    )


def _make_session(prefs: Prefs, api_key: str, system_prompt: str) -> LlmSession:
    return _WebOpenAISession(
        api_endpoint_url=prefs.llm_url,
        token=api_key,
        model=prefs.llm_model,
        api_type="openai",
        system_prompt=system_prompt,
        extra_params=prefs.llm_speaker_assign_extra_params,
        timeout=SPEAKER_ASSIGN_LLM_TIMEOUT,
    )


def _send(llm: LlmSession, prompt: str) -> LlmRequestResult:
    started = monotonic()
    try:
        reply = llm.send(prompt)
    except (requests.RequestException, WebBackendError) as error:
        return LlmRequestResult("", "", monotonic() - started, error=error)
    return LlmRequestResult(
        reply, "", monotonic() - started, finish_reason=llm.last_finish_reason,
        input_tokens=llm.last_input_tokens, output_tokens=llm.last_output_tokens,
        reasoning_tokens=llm.last_reasoning_tokens,
    )


class _SanitizedHttpError(requests.HTTPError):
    """A provider status with no response text, request headers or raw JSON."""

    def __init__(self, status: int, code: str = "", retry_after: float | None = None) -> None:
        response = requests.Response()
        response.status_code = status
        super().__init__(f"OpenAI request failed with HTTP {status}.", response=response)
        self.code = code
        self.retry_after = retry_after


def _request_error_message(error: Exception) -> str:
    if isinstance(error, _SanitizedHttpError):
        if error.code == "context_length_exceeded":
            return "This text exceeds the OpenAI model’s context limit. Try a model with a larger context window."
        if error.code == "insufficient_quota":
            return "OpenAI reported insufficient API quota. Check billing and usage for the API key."
        if error.response is not None:
            status = error.response.status_code
            if status in (401, 403):
                return "OpenAI denied the request. Check the API key and its project permissions."
            if status == 429:
                return "OpenAI rate-limited the request. Wait briefly and retry."
            if status in (400, 404):
                return f"OpenAI rejected the request (HTTP {status}). Check the model and reasoning effort."
        return str(error)
    if isinstance(error, requests.Timeout):
        return "The OpenAI request timed out. Try again."
    if isinstance(error, requests.ConnectionError):
        return "Could not connect to OpenAI. Check the network connection and retry."
    return "OpenAI did not return a usable answer. Try again."


class _WebOpenAISession(LlmSession):
    """Use the upstream chat state with a transport scoped to a pasted key."""

    def call_openai(self, payload, on_chunk, interrupt_event=None, on_reasoning=None) -> str:
        if "temperature" not in self.extra_params:
            payload.pop("temperature", None)
        if urlsplit(self.api_endpoint_url).hostname == "api.openai.com":
            payload["store"] = False
        if self.token and any(self.token in message["content"] for message in payload["messages"]):
            raise WebBackendError("The request text contains the API key. Remove it from the text before retrying.")
        try:
            with requests.Session() as http:
                # Disable .netrc auth overrides and ambient proxy configuration.
                http.trust_env = False
                with http.post(
                    self.api_endpoint_url,
                    headers={"Authorization": f"Bearer {self.token}"} if self.token else {},
                    json=payload,
                    timeout=self.timeout,
                    allow_redirects=False,
                ) as response:
                    if response.status_code != 200:
                        delay = retry_after_seconds(response.headers) if response.status_code == 429 else None
                        raise _SanitizedHttpError(response.status_code, _safe_error_code(response), delay)
                    body = response.json()
                    choice = body["choices"][0]
                    content = choice["message"]["content"]
                    self._record_usage(body.get("usage"), "completion_tokens", "prompt_tokens")
                    finish_reason = choice.get("finish_reason")
                    self.last_finish_reason = finish_reason if finish_reason in _FINISH_REASONS else None
        except _SanitizedHttpError:
            raise
        except requests.Timeout:
            raise requests.Timeout("OpenAI request timed out.") from None
        except requests.RequestException:
            raise requests.ConnectionError("Could not connect to OpenAI.") from None
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise WebBackendError("OpenAI returned an invalid response.") from None
        if content is None:
            return ""
        if not isinstance(content, str) or (self.token and self.token in content):
            raise WebBackendError("OpenAI returned an invalid response.")
        return content


def _safe_error_code(response: requests.Response) -> str:
    try:
        code = response.json()["error"]["code"]
    except (KeyError, TypeError, ValueError):
        return ""
    return code if code in ("context_length_exceeded", "insufficient_quota") else ""
