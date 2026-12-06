from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import wave

import pytest

from tts_audiobook_tool import web_series_cast
from tts_audiobook_tool.app_types import Book
from tts_audiobook_tool.speaker_assign.roster import Roster, RosterCharacter
from tts_audiobook_tool.web_backend import BookSession, GENDER_DEFAULT_CAST_ROLES
from tts_audiobook_tool.web_render import RenderVoice
from tts_audiobook_tool.web_series_cast import (
    SeriesCastError,
    SeriesRoleAssignment,
    apply_series_cast,
    list_series,
    save_series_role,
    save_series_roles,
    save_series_reference_sets,
    scoped_voice_choices,
    scoped_voice_ids,
    scoped_voice_labels,
    select_series_reference,
    series_roles,
    series_voice_ids,
    unlink_series_role,
)
from tts_audiobook_tool.web_voices import create_voice, delete_voice, load_voice, save_voice


def test_series_roles_use_voice_ids_and_aliases_across_books(tmp_path):
    series_root, voice_root = tmp_path / "series", tmp_path / "voices"
    def create(name):
        return create_voice(RenderVoice(name=name), root=voice_root).voice_id

    speaker = create("Book 1 actor")
    narrator = create("Narration")
    unrelated = create("Different actor")
    source = [
        SeriesRoleAssignment("Aveline", speaker, ("Captain Vale",)),
        SeriesRoleAssignment("Original narrator", narrator, narrator=True),
    ]
    assert save_series_roles(" Vale Chronicles ", source, root=series_root, voice_root=voice_root) == (
        "Aveline", "Original narrator",
    )
    assert save_series_roles(
        "vale  chronicles", [SeriesRoleAssignment("Aveline", unrelated)],
        root=series_root, voice_root=voice_root,
    ) == ()
    save_series_role("Elsewhere", "Captain Vale", unrelated, root=series_root, voice_root=voice_root)
    assert list_series(root=series_root) == ["Elsewhere", "Vale Chronicles"]
    assert series_roles("vale chronicles", root=series_root) == tuple(source)
    assert series_voice_ids("vale chronicles", root=series_root) == {speaker, narrator}

    save_voice(speaker, RenderVoice(name="Renamed actor"), root=voice_root)
    book = BookSession(Book([]), str(tmp_path), roster=Roster((
        RosterCharacter("BOOK_TWO_NARRATOR", "New narrator", is_narrator=True),
        RosterCharacter("VALE", "Captain Vale"),
    )))
    result = apply_series_cast("Vale Chronicles", book, {}, root=series_root, voice_root=voice_root)
    assert result.cast["VALE"].name == "Renamed actor"
    assert result.narrator.summary.voice_id == narrator
    assert result.assigned == ("Narrator", "Captain Vale")
    assert apply_series_cast("Elsewhere", book, {}, root=series_root, voice_root=voice_root).cast["VALE"].name == (
        "Different actor"
    )

    save_series_role("Vale Chronicles", "Aveline", unrelated, root=series_root, voice_root=voice_root)
    assert series_voice_ids("Vale Chronicles", root=series_root) == {unrelated, narrator}


def test_series_apply_keeps_manual_cast_and_skips_ambiguous_or_unavailable_roles(tmp_path):
    series_root, voice_root = tmp_path / "series", tmp_path / "voices"
    voice = create_voice(RenderVoice(name="Available"), root=voice_root).voice_id
    removed = create_voice(RenderVoice(name="Removed"), root=voice_root).voice_id
    save_series_roles(
        "Saga",
        [
            SeriesRoleAssignment("Narrator", voice, ("Disembodied Voice",), narrator=True),
            SeriesRoleAssignment("Aleth", voice, ("The friend",)),
            SeriesRoleAssignment("Berin", voice, ("The friend",)),
            SeriesRoleAssignment("Crow", voice),
            SeriesRoleAssignment("Dalia", removed),
            SeriesRoleAssignment("Farron", voice, ("Elder Farron",)),
            SeriesRoleAssignment("Astra", voice, ("Sky Captain",)),
        ],
        root=series_root, voice_root=voice_root,
    )
    delete_voice(removed, root=voice_root)
    session = BookSession(Book([]), str(tmp_path), roster=Roster((
        RosterCharacter("AMBIGUOUS", "The friend"),
        RosterCharacter("CROW_ONE", "Crow"),
        RosterCharacter("CROW_TWO", "Crow"),
        RosterCharacter("DALIA", "Dalia"),
        RosterCharacter("FARRON", "Farron"),
        RosterCharacter("ELDER_FARRON", "Elder Farron"),
        RosterCharacter("ASTRA", "Astra", ("Sky Captain",)),
        RosterCharacter("NEW", "New character"),
        RosterCharacter("VOICE", "Disembodied Voice"),
    )))
    default_gender = next(iter(GENDER_DEFAULT_CAST_ROLES))
    manual = {"FARRON": RenderVoice(), default_gender: RenderVoice(name="Manual fallback")}
    result = apply_series_cast(
        "Saga", session, manual, narrator_has_assignment=True, root=series_root, voice_root=voice_root,
    )
    assert result.cast == {**manual, "ASTRA": RenderVoice(name="Available")} and result.narrator is None
    assert result.assigned == ("Astra",)
    assert result.kept == ("Narrator", "Farron")
    assert result.ambiguous == ("The friend", "Crow", "Crow", "Elder Farron")
    assert result.unavailable == ("Dalia",)
    assert result.unmatched == ("New character", "Disembodied Voice")
    assert "Saved voice unavailable for Dalia." in result.message
    with pytest.raises(SeriesCastError, match="Choose a series"):
        apply_series_cast("Another saga", session, manual, root=series_root, voice_root=voice_root)


def test_alias_replacement_preserves_canonical_mapping_and_guarded_unlink_keeps_voice(tmp_path):
    root, voice_root = tmp_path / "series", tmp_path / "voices"
    original = create_voice(RenderVoice(name="Elizabeth reference"), root=voice_root).voice_id
    reviewed = create_voice(RenderVoice(name="Replacement reference"), root=voice_root).voice_id
    save_series_role("Saga", "Elizabeth", original, aliases=("Beth",), root=root, voice_root=voice_root)
    incoming = SeriesRoleAssignment("Beth", reviewed, ("Elizabeth", "Liz"))
    assert save_series_roles("Saga", [incoming], root=root, voice_root=voice_root) == ()
    with pytest.raises(SeriesCastError, match="role changed"):
        save_series_roles(
            "Saga", [incoming], replace_existing=True, expected_voice_id=reviewed, root=root, voice_root=voice_root,
        )
    assert save_series_roles(
        "Saga", [incoming], replace_existing=True, expected_voice_id=original,
        return_voice_ids=True, root=root, voice_root=voice_root,
    ) == (reviewed,)
    assert series_roles("Saga", root=root) == (SeriesRoleAssignment("Elizabeth", reviewed, ("Beth", "Liz")),)
    assert not unlink_series_role("Saga", "beth", expected_voice_id=reviewed, root=root)
    assert not unlink_series_role("Saga", "elizabeth", expected_voice_id=original, root=root)
    assert unlink_series_role("Saga", "elizabeth", expected_voice_id=reviewed, root=root)
    assert series_roles("Saga", root=root) == ()
    assert load_voice(reviewed, root=voice_root).voice.name == "Replacement reference"
    assert load_voice(original, root=voice_root).voice.name == "Elizabeth reference"


def test_ambiguous_bulk_skips_overlapping_primary_names_and_keeps_shared_secondary_aliases(tmp_path):
    root, voice_root = tmp_path / "series", tmp_path / "voices"
    name = "Saga — The friend · take 1"
    voice = create_voice(RenderVoice(name=name), root=voice_root).voice_id
    assert save_series_roles("Saga", [
        SeriesRoleAssignment("Elizabeth", voice, ("Beth",)),
        SeriesRoleAssignment("Beth", voice, ("Elizabeth",)),
        SeriesRoleAssignment("Aleth", voice, ("The friend",)),
        SeriesRoleAssignment("Berin", voice, ("The friend",)),
    ], root=root, voice_root=voice_root) == ("Aleth", "Berin")
    assert save_series_roles(
        "Saga", [SeriesRoleAssignment("The friend", voice)], root=root, voice_root=voice_root,
    ) == ()
    with pytest.raises(SeriesCastError, match="ambiguous series alias"):
        save_series_role("Saga", "The friend", voice, root=root, voice_root=voice_root)
    assert [item.role for item in series_roles("Saga", root=root)] == ["Aleth", "Berin"]
    assert scoped_voice_labels("series:Saga", [(name, voice)], root=root) == {
        voice: "Aleth [The friend] / Berin [The friend] · take 1",
    }


def test_concurrent_saves_do_not_create_an_alias_duplicate(tmp_path):
    root, voice_root = tmp_path / "series", tmp_path / "voices"
    first = create_voice(RenderVoice(name="First"), root=voice_root).voice_id
    second = create_voice(RenderVoice(name="Second"), root=voice_root).voice_id
    ready = Barrier(2)

    def save(assignment):
        ready.wait(timeout=5)
        return save_series_roles("Saga", [assignment], root=root, voice_root=voice_root)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, [
            SeriesRoleAssignment("Elizabeth", first, ("Beth",)),
            SeriesRoleAssignment("Beth", second, ("Elizabeth",)),
        ]))
    assert sum(map(len, results)) == 1
    assert len(series_roles("Saga", root=root)) == 1


def test_series_reference_set_persists_preference_and_rejects_short_or_duplicate_audio(tmp_path):
    series_root, voice_root = tmp_path / "series", tmp_path / "voices"

    def reference(label, seconds, level):
        clip = tmp_path / f"{label}.wav"
        with wave.open(str(clip), "wb") as audio:
            audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes([level, 0]) * round(seconds * 8000))
        return create_voice(
            RenderVoice(name=label, reference_path=str(clip), transcript="Speech."),
            root=voice_root, upload_root=tmp_path,
        ).voice_id

    short = reference("Short", 9.99, 20)
    clip_names = ("Saga — The Captain · take 1", "Saga — Mara · take 2", "Saga — Dock recording · take 3")
    first, second, third = (reference(name, 11, 30 + index) for index, name in enumerate(clip_names))
    duplicate = reference("Duplicate", 11, 30)
    save_series_role("Saga", "Mara", short, root=series_root, voice_root=voice_root)
    legacy, = series_roles("Saga", root=series_root)
    assert legacy.options == (short,)
    book = BookSession(Book([]), str(tmp_path), roster=Roster((RosterCharacter("MARA", "Mara"),)))
    assert apply_series_cast("Saga", book, {}, root=series_root, voice_root=voice_root).unavailable == ("Mara",)
    options = (first, second, third)
    saved = SeriesRoleAssignment("Mara", first, ("Captain Mara", "The Captain"), reference_voice_ids=options)
    for invalid, message in ((short, "at least 10 seconds"), (duplicate, "repeated audio")):
        with pytest.raises(SeriesCastError, match=message):
            save_series_reference_sets(
                "Saga", [SeriesRoleAssignment("Mara", first, reference_voice_ids=(first, invalid))],
                expected={"mara": legacy}, root=series_root, voice_root=voice_root,
            )
        assert series_roles("Saga", root=series_root) == (legacy,)
    assert save_series_reference_sets(
        "Saga", [saved], expected={"mara": legacy}, root=series_root, voice_root=voice_root,
    ) == options
    assert series_roles("Saga", root=series_root) == (saved,)
    assert scoped_voice_ids("", (short, *options), root=series_root) == {short}
    assert scoped_voice_ids("series:Saga", (), root=series_root) == set(options)
    library_choices = [("Short", short), *zip(clip_names, options, strict=True)]
    labels = scoped_voice_labels("series:Saga", library_choices, root=series_root)
    assert scoped_voice_choices(library_choices, labels, short) == [
        ("Short (current selection)", short),
        ("Mara [Captain Mara, The Captain] · take 1", first),
        ("Mara [Captain Mara, The Captain] · take 2", second),
        (f"Mara [Captain Mara, The Captain] — {clip_names[2]}", third),
    ]
    select_series_reference("Saga", "mara", second, root=series_root, voice_root=voice_root)
    changed, = series_roles("Saga", root=series_root)
    assert changed.voice_id == second and changed.options == options
    assert apply_series_cast("Saga", book, {}, root=series_root, voice_root=voice_root).cast["MARA"].name == clip_names[1]
    assert load_voice(short, root=voice_root).voice.name == "Short"
    with pytest.raises(SeriesCastError, match="cast changed"):
        save_series_reference_sets(
            "Saga", [saved], expected={"mara": saved}, root=series_root, voice_root=voice_root,
        )
    assert series_roles("Saga", root=series_root) == (changed,)


def test_simultaneous_confirmed_roles_keep_the_guessed_alias_with_only_one_owner(tmp_path, monkeypatch):
    root, voice_root = tmp_path / "series", tmp_path / "voices"
    monkeypatch.setattr(web_series_cast, "_check_reference_options", lambda *_: None)
    voices = {role: create_voice(RenderVoice(name=role), root=voice_root).voice_id for role in ("Nia", "Ren")}
    gate = Barrier(2)

    def save(role):
        gate.wait(timeout=5)
        assignment = SeriesRoleAssignment(role, voices[role], ("Mara",))
        return save_series_reference_sets(
            "Saga", [assignment], expected={assignment.key: None}, confirmed_names=True, root=root, voice_root=voice_root,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(save, voices)) == [(voice_id,) for voice_id in voices.values()]
    saved = series_roles("Saga", root=root)
    assert {role.role: role.voice_id for role in saved} == voices
    assert sum("Mara" in role.aliases for role in saved) == 1
