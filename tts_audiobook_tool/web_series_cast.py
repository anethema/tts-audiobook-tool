"""Persist approved voice links and match them against a book's cast."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import json
from math import isfinite
from pathlib import Path
import re

from filelock import FileLock, Timeout
import soundfile

from tts_audiobook_tool.app_support.JsonSaveUtil import JsonArtifactType, JsonSaveUtil
from tts_audiobook_tool.speaker_assign.roster import name_key
from tts_audiobook_tool.web_backend import BookSession
from tts_audiobook_tool.web_character_labels import character_alias_label
from tts_audiobook_tool.web_projects import WebProjectError, _project_root
from tts_audiobook_tool.web_render import RenderVoice
from tts_audiobook_tool.web_voices import SavedVoice, WebVoiceError, load_voice


DEFAULT_VOICE_SCOPE = ""
ALL_VOICE_SCOPE = "all"
_SERIES_PREFIX = "series:"
SERIES_REFERENCE_MINIMUM = 10.0
MAX_SERIES_REFERENCES = 3


class SeriesCastError(ValueError):
    """A series cast error suitable for display in the browser."""


@dataclass(frozen=True)
class SeriesRoleAssignment:
    role: str
    voice_id: str
    aliases: tuple[str, ...] = ()
    narrator: bool = False
    reference_voice_ids: tuple[str, ...] = ()

    @property
    def options(self) -> tuple[str, ...]:
        return self.reference_voice_ids or (self.voice_id,)

    @property
    def key(self) -> str:
        return "" if self.narrator else name_key(self.role)

    @property
    def name_keys(self) -> set[str]:
        return {name_key(value) for value in (self.role, *self.aliases)}


@dataclass(frozen=True)
class SeriesCastApplication:
    cast: dict[str, RenderVoice]
    narrator: SavedVoice | None
    assigned: tuple[str, ...]
    kept: tuple[str, ...]
    unmatched: tuple[str, ...]
    ambiguous: tuple[str, ...]
    unavailable: tuple[str, ...]

    @property
    def message(self) -> str:
        lines = [f"Applied voices to {', '.join(self.assigned)}." if self.assigned else "No series voices applied."]
        for label, roles in (
            ("Kept existing assignments for", self.kept),
            ("No series voice for", self.unmatched),
            ("Ambiguous series matches for", self.ambiguous),
            ("Saved voice unavailable for", self.unavailable),
        ):
            if roles:
                lines.append(f"{label} {', '.join(roles)}.")
        return "\n".join(lines)


def _label(value: str, kind: str) -> str:
    if not isinstance(value, str):
        raise SeriesCastError(f"Enter a {kind}.")
    value = value.strip()
    if not value or len(value) > 200 or len(value.splitlines()) != 1 or "\x00" in value:
        raise SeriesCastError(f"Enter a {kind} of up to 200 characters on one line.")
    return value


def _directory(root: Path | str | None, *, create: bool = False) -> Path:
    if root is None:
        root = Path.home() / ".local/share/tts-audiobook-tool/series-casts"
    try:
        return _project_root(root, create=create)
    except WebProjectError as exc:
        raise SeriesCastError("The series cast folder must be a private directory owned by the current user.") from exc


def _voice_id_valid(voice_id: str) -> bool:
    return isinstance(voice_id, str) and bool(re.fullmatch(r"[0-9a-f]{32}", voice_id))


def _assignment(
    role: str, voice_id: str, aliases: Iterable[str], narrator: bool,
    reference_voice_ids: tuple[str, ...] | list[str] = (),
) -> SeriesRoleAssignment:
    if not _voice_id_valid(voice_id):
        raise SeriesCastError("Choose a saved voice to link to the series.")
    if not isinstance(aliases, (tuple, list)) or type(narrator) is not bool:
        raise SeriesCastError("Invalid series role.")
    if (not isinstance(reference_voice_ids, (tuple, list))
            or len(reference_voice_ids) > MAX_SERIES_REFERENCES
            or not all(_voice_id_valid(option) for option in reference_voice_ids)
            or len(set(reference_voice_ids)) != len(reference_voice_ids)
            or (reference_voice_ids and voice_id not in reference_voice_ids)):
        raise SeriesCastError("Choose up to three distinct saved references and a preferred clip.")
    aliases = tuple(dict.fromkeys(_label(alias, "character alias") for alias in aliases if alias))
    return SeriesRoleAssignment(_label(role, "character name"), voice_id, aliases, narrator, tuple(reference_voice_ids))


def _read_index(directory: Path) -> dict[str, tuple[str, dict[str, SeriesRoleAssignment]]]:
    path = directory / "series.json"
    try:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise OSError
        if not path.exists():
            return {}
        with path.open(encoding="utf-8") as source:
            payload = json.load(source)
        if (type(payload["version"]) is not int or payload["version"] not in {1, 2}
                or not isinstance(payload["series"], list)):
            raise ValueError
        index = {}
        for item in payload["series"]:
            series = _label(item["name"], "series name")
            roles = {}
            for role in item["roles"]:
                assignment = _assignment(**role)
                if assignment.key in roles:
                    raise ValueError
                roles[assignment.key] = assignment
            key = name_key(series)
            if key in index:
                raise ValueError
            index[key] = (series, roles)
        return index
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise SeriesCastError("The saved series cast could not be read.") from exc


def list_series(*, root: Path | str | None = None) -> list[str]:
    index = _read_index(_directory(root))
    return [index[key][0] for key in sorted(index)]


def series_roles(series: str, *, root: Path | str | None = None) -> tuple[SeriesRoleAssignment, ...]:
    index = _read_index(_directory(root))
    _, roles = index.get(name_key(_label(series, "series name")), ("", {}))
    return tuple(roles.values())


def series_voice_ids(series: str, *, root: Path | str | None = None) -> frozenset[str]:
    return frozenset(option for role in series_roles(series, root=root) for option in role.options)


def voice_scope_choices(series_names: Iterable[str] = ()) -> list[tuple[str, str]]:
    return [
        ("Library voices", DEFAULT_VOICE_SCOPE), ("All voices", ALL_VOICE_SCOPE),
        *((name, _SERIES_PREFIX + name) for name in series_names),
    ]


def selected_series_name(scope: str | None) -> str | None:
    if scope and scope.startswith(_SERIES_PREFIX):
        return scope[len(_SERIES_PREFIX):]
    return None


def scoped_voice_ids(
    scope: str | None, library_ids: Iterable[str], *, root: Path | str | None = None,
) -> frozenset[str] | None:
    if scope is None or scope == ALL_VOICE_SCOPE:
        return None
    if series := selected_series_name(scope):
        return series_voice_ids(series, root=root)
    index = _read_index(_directory(root))
    filed = {option for _, roles in index.values() for role in roles.values() for option in role.options}
    return frozenset(library_ids) - filed


def scoped_voice_labels(
    scope: str | None, choices: list[tuple[str, str]], *, root: Path | str | None = None,
) -> dict[str, str] | None:
    """Return display labels for selectable voices, or None for an unrestricted library."""
    if series := selected_series_name(scope):
        roles_by_voice: dict[str, list[SeriesRoleAssignment]] = defaultdict(list)
        for role in series_roles(series, root=root):
            for voice_id in role.options:
                roles_by_voice[voice_id].append(role)

        labels = {}
        series_prefix = f"{name_key(series)} — "
        for name, voice_id in choices:
            if not (roles := roles_by_voice.get(voice_id)):
                continue
            role_label = " / ".join(character_alias_label(role.role, role.aliases) for role in roles)
            saved_name = name_key(name)
            clip_name = saved_name.removeprefix(series_prefix)
            take = re.fullmatch(r"(.+)( · take [1-9][0-9]*)", clip_name) if saved_name != clip_name else None
            if take and any(take[1] in role.name_keys for role in roles):
                labels[voice_id] = f"{role_label}{take[2]}"
            elif any(clip_name in role.name_keys and len(role.options) == 1 for role in roles):
                labels[voice_id] = role_label
            else:
                labels[voice_id] = f"{role_label} — {name}"
        return labels

    allowed = scoped_voice_ids(scope, (voice_id for _, voice_id in choices), root=root)
    if allowed is None:
        return None
    return {voice_id: name for name, voice_id in choices if voice_id in allowed}


def scoped_voice_choices(
    choices: list[tuple[str, str]], labels: dict[str, str] | None, current: str | None,
) -> list[tuple[str, str]]:
    if labels is None:
        return choices
    return [
        (labels.get(voice_id, f"{name} (current selection)"), voice_id)
        for name, voice_id in choices if voice_id in labels or voice_id == current
    ]


def _role_names(role: str, aliases: Iterable[str], narrator: bool) -> set[str]:
    return {""} if narrator else {name_key(value) for value in (role, *aliases) if value.strip()}


def matching_series_roles(
    saved: Iterable[SeriesRoleAssignment], role: str, aliases: Iterable[str], narrator: bool,
) -> tuple[SeriesRoleAssignment, ...]:
    """Resolve primary names without merging distinct roles that share a secondary alias."""
    primary = "" if narrator else name_key(role)
    names = _role_names(role, aliases, narrator)
    return tuple(
        item for item in saved if item.narrator == narrator
        and (item.key in names or primary in item.name_keys)
    )


def confirmed_series_role(
    saved: Iterable[SeriesRoleAssignment], name: str, narrator: bool,
) -> SeriesRoleAssignment | None:
    """Resolve a name explicitly chosen by the listener."""
    saved = tuple(saved)
    key = "" if narrator else name_key(name)
    exact = next((item for item in saved if item.key == key and item.narrator == narrator), None)
    if exact is not None:
        return exact
    matches = matching_series_roles(saved, name, (), narrator)
    if len(matches) > 1:
        raise SeriesCastError(f"{name} matches more than one saved character. Enter the saved character's name.")
    return matches[0] if matches else None


def ambiguous_series_roles(roles: Iterable[tuple[str, Iterable[str], bool]]) -> set[int]:
    """Positions whose names overlap another proposal in the same bulk batch."""
    roles = tuple(roles)
    names = [_role_names(role, aliases, narrator) for role, aliases, narrator in roles]
    primary = ["" if narrator else name_key(role) for role, _, narrator in roles]
    counts = Counter(name for keys in names for name in keys)
    primary_count = Counter(primary)
    return {
        index for index, (key, keys) in enumerate(zip(primary, names, strict=True))
        if counts[key] > 1 or any(primary_count[alias] > 0 for alias in keys - {key})
    }


@contextmanager
def _edit_index(directory: Path):
    lock = directory / ".series.lock"
    try:
        if lock.is_symlink() or (lock.exists() and not lock.is_file()):
            raise OSError
        with FileLock(lock, timeout=10, mode=0o600):
            yield _read_index(directory)
    except Timeout as exc:
        raise SeriesCastError("The series cast is busy. Try again.") from exc
    except (OSError, WebVoiceError) as exc:
        raise SeriesCastError("The series cast could not be saved. Check that its voices are in your library.") from exc


def _write_index(directory: Path, index: dict) -> None:
    error = JsonSaveUtil.save(
        JsonArtifactType.SPEAKER_VOICES, directory / "series.json",
        lambda: {
            "version": 2,
            "series": [
                {"name": name, "roles": [asdict(role) for role in roles.values()]}
                for name, roles in index.values()
            ],
        },
    )
    if error:
        raise SeriesCastError("The series cast could not be saved.")


def _replacement(saved: SeriesRoleAssignment, incoming: SeriesRoleAssignment) -> SeriesRoleAssignment:
    aliases = list(saved.aliases)
    names = saved.name_keys
    for name in (incoming.role, *incoming.aliases):
        key = name_key(name)
        if key not in names:
            aliases.append(name)
            names.add(key)
    return replace(saved, voice_id=incoming.voice_id, aliases=tuple(aliases),
                   reference_voice_ids=incoming.reference_voice_ids)


def save_series_roles(
    series: str, assignments: Iterable[SeriesRoleAssignment], *, replace_existing: bool = False,
    expected_voice_id: str | None = None, return_voice_ids: bool = False,
    root: Path | str | None = None, voice_root: Path | str | None = None,
) -> tuple[str, ...]:
    """Store reviewed voice IDs in one update and retain existing roles by default."""
    series = _label(series, "series name")
    key = name_key(series)
    proposals = [_assignment(item.role, item.voice_id, item.aliases, item.narrator) for item in assignments]
    if expected_voice_id is not None and (not replace_existing or len(proposals) != 1):
        raise SeriesCastError("Review one existing role before replacing its voice.")
    conflicts = ambiguous_series_roles((item.role, item.aliases, item.narrator) for item in proposals)
    if conflicts and replace_existing:
        raise SeriesCastError("These samples match conflicting character names or aliases.")
    directory = _directory(root, create=True)
    with _edit_index(directory) as index:
        name, roles = index.get(key, (series, {}))
        saved = []
        approved = set()
        for position, item in enumerate(proposals):
            if position in conflicts:
                continue
            matches = matching_series_roles(roles.values(), item.role, item.aliases, item.narrator)
            if matches and not replace_existing:
                continue
            if len(matches) > 1:
                raise SeriesCastError(f"{item.role} has an ambiguous series alias. Review the saved cast.")
            prior = matches[0] if matches else None
            if expected_voice_id is not None and (prior is None or prior.voice_id != expected_voice_id):
                raise SeriesCastError("This series role changed. Select the sample again to review the current action.")
            if item.voice_id not in approved:
                load_voice(item.voice_id, root=voice_root)
                approved.add(item.voice_id)
            assignment = _replacement(prior, item) if prior is not None else item
            roles[assignment.key] = assignment
            saved.append(item.voice_id if return_voice_ids else item.role)
        if saved:
            index[key] = (name, roles)
            _write_index(directory, index)
        return tuple(saved)


def save_series_role(
    series: str, role: str, voice_id: str, *, aliases: tuple[str, ...] = (), narrator: bool = False,
    root: Path | str | None = None, voice_root: Path | str | None = None,
) -> None:
    save_series_roles(
        series, [SeriesRoleAssignment(role, voice_id, aliases, narrator)], replace_existing=True,
        root=root, voice_root=voice_root,
    )


def series_reference_duration(voice: RenderVoice) -> float | None:
    if not voice.reference_path:
        return None
    try:
        info = soundfile.info(voice.reference_path)
    except (OSError, RuntimeError):
        return None
    if info.samplerate < 1:
        return None
    end = info.frames / info.samplerate
    if voice.trim_end is not None:
        end = min(end, voice.trim_end)
    return max(0.0, end - voice.trim_start)


def _check_reference_options(
    assignment: SeriesRoleAssignment, minimum: float, voice_root: Path | str | None,
) -> None:
    paths = set()
    for voice_id in assignment.options:
        voice = load_voice(voice_id, root=voice_root).voice
        duration = series_reference_duration(voice)
        if duration is None or duration < minimum:
            raise SeriesCastError(f"{assignment.role} needs a playable reference at least {minimum:g} seconds long.")
        if voice.reference_path in paths:
            raise SeriesCastError(f"{assignment.role} has repeated audio. Save distinct reference clips.")
        paths.add(voice.reference_path)


def save_series_reference_sets(
    series: str, assignments: Iterable[SeriesRoleAssignment], *,
    expected: Mapping[str, SeriesRoleAssignment | None] | None = None, minimum_duration: float = SERIES_REFERENCE_MINIMUM,
    confirmed_names: bool = False,
    root: Path | str | None = None, voice_root: Path | str | None = None,
) -> tuple[str, ...]:
    """Publish verified clip sets and return their library IDs.

    An optional expected map holds the prior assignment (or None) under each incoming role's key.
    Confirmed names resolve independently of their proposed aliases.
    """
    series = _label(series, "series name")
    key = name_key(series)
    if not isfinite(minimum_duration):
        raise SeriesCastError("Invalid minimum reference duration.")
    minimum = max(SERIES_REFERENCE_MINIMUM, minimum_duration)
    proposals = [
        _assignment(item.role, item.voice_id, item.aliases, item.narrator, item.options) for item in assignments
    ]
    if not proposals:
        return ()
    if not confirmed_names and ambiguous_series_roles((item.role, item.aliases, item.narrator) for item in proposals):
        raise SeriesCastError("These samples match conflicting character names or aliases.")
    directory = _directory(root, create=True)
    with _edit_index(directory) as index:
        name, roles = index.get(key, (series, {}))
        saved = []
        seen = set()
        for item in proposals:
            if confirmed_names:
                prior = confirmed_series_role(roles.values(), item.role, item.narrator)
                claimed = {name for other in roles.values() if other is not prior and other.narrator == item.narrator
                           for name in other.name_keys}
                item = replace(item, aliases=tuple(alias for alias in item.aliases if name_key(alias) not in claimed))
            else:
                matches = matching_series_roles(roles.values(), item.role, item.aliases, item.narrator)
                if len(matches) > 1:
                    raise SeriesCastError(f"{item.role} has an ambiguous series alias. Review the saved cast.")
                prior = matches[0] if matches else None
            if expected is not None and (item.key not in expected or prior != expected[item.key]):
                raise SeriesCastError("The saved cast changed. Review the current references and try again.")
            assignment = _replacement(prior, item) if prior is not None else item
            if assignment.key in seen:
                raise SeriesCastError(f"More than one proposal matches {assignment.role}. Review the saved cast.")
            seen.add(assignment.key)
            _check_reference_options(assignment, minimum, voice_root)
            roles[assignment.key] = assignment
            saved.extend(assignment.options)
        index[key] = (name, roles)
        _write_index(directory, index)
    return tuple(saved)


def select_series_reference(
    series: str, role_key: str, voice_id: str, *, root: Path | str | None = None, voice_root: Path | str | None = None,
) -> None:
    """Set which saved clip Apply series cast will use for this role."""
    series_key = name_key(_label(series, "series name"))
    if not isinstance(role_key, str) or not _voice_id_valid(voice_id):
        raise SeriesCastError("Choose a saved series clip.")
    directory = _directory(root)
    if not directory.is_dir():
        raise SeriesCastError("Choose a saved series clip.")
    with _edit_index(directory) as index:
        _, roles = index.get(series_key, ("", {}))
        role = roles.get(role_key)
        if role is None or voice_id not in role.options:
            raise SeriesCastError("This reference no longer belongs to the selected role.")
        selected = replace(role, voice_id=voice_id)
        _check_reference_options(replace(selected, reference_voice_ids=(voice_id,)), SERIES_REFERENCE_MINIMUM, voice_root)
        if selected != role:
            roles[role_key] = selected
            _write_index(directory, index)


def unlink_series_role(
    series: str, canonical_key: str, *, expected_voice_id: str, root: Path | str | None = None,
) -> bool:
    """Remove one canonical mapping only if its voice still matches; retain the library voice."""
    series_key = name_key(_label(series, "series name"))
    if (
        not isinstance(canonical_key, str) or canonical_key != name_key(canonical_key)
        or not isinstance(expected_voice_id, str) or not re.fullmatch(r"[0-9a-f]{32}", expected_voice_id)
    ):
        raise SeriesCastError("Choose the exact saved role key and voice ID.")
    directory = _directory(root)
    if not directory.is_dir():
        return False
    with _edit_index(directory) as index:
        _, roles = index.get(series_key, ("", {}))
        role = roles.get(canonical_key)
        if role is None or role.voice_id != expected_voice_id:
            return False
        del roles[canonical_key]
        _write_index(directory, index)
        return True


def apply_series_cast(
    series: str, session: BookSession, current_cast: Mapping[str, RenderVoice], *,
    narrator_has_assignment: bool = False, root: Path | str | None = None, voice_root: Path | str | None = None,
) -> SeriesCastApplication:
    roles = series_roles(series, root=root)
    if not roles:
        raise SeriesCastError("Choose a series with saved voice assignments.")
    narrator_role = next((role for role in roles if role.narrator), None)
    character_roles = [role for role in roles if not role.narrator]
    role_positions_by_name: dict[str, list[int]] = defaultdict(list)
    for position, role in enumerate(character_roles):
        for key in role.name_keys:
            role_positions_by_name[key].append(position)
    characters = [
        character for character in (session.roster.characters if session.roster is not None else ())
        if not character.is_narrator and character.id != "NARRATOR"
    ]
    candidates = {}
    for character in characters:
        # Several aliases can match one saved role. Keep each role once in saved order.
        positions = {position for key in character.name_keys() for position in role_positions_by_name.get(key, ())}
        candidates[character.id] = [character_roles[position] for position in sorted(positions)]
    occurrences = Counter(role.key for matches in candidates.values() for role in matches)
    resolved_voices: dict[str, SavedVoice | None] = {}

    def resolve(role: SeriesRoleAssignment) -> SavedVoice | None:
        if role.voice_id not in resolved_voices:
            try:
                saved = load_voice(role.voice_id, root=voice_root)
                if role.reference_voice_ids or saved.voice.reference_path is not None:
                    duration = series_reference_duration(saved.voice)
                    if duration is None or duration < SERIES_REFERENCE_MINIMUM:
                        saved = None
                resolved_voices[role.voice_id] = saved
            except (OSError, WebVoiceError):
                resolved_voices[role.voice_id] = None
        return resolved_voices[role.voice_id]

    narrator = None
    cast = dict(current_cast)
    assigned, kept, unmatched, ambiguous, unavailable = [], [], [], [], []
    if narrator_role is not None:
        if narrator_has_assignment:
            kept.append("Narrator")
        elif (narrator := resolve(narrator_role)) is not None:
            assigned.append("Narrator")
        else:
            unavailable.append("Narrator")

    for character in characters:
        matches = candidates[character.id]
        if character.id in current_cast:
            kept.append(character.name)
        elif not matches:
            unmatched.append(character.name)
        elif len(matches) > 1 or occurrences[matches[0].key] > 1:
            ambiguous.append(character.name)
        elif (voice := resolve(matches[0])) is not None:
            cast[character.id] = voice.voice
            assigned.append(character.name)
        else:
            unavailable.append(character.name)

    return SeriesCastApplication(cast, narrator, tuple(assigned), tuple(kept), tuple(unmatched), tuple(ambiguous), tuple(unavailable))
