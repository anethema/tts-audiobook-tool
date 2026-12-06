import json

import pytest

from tts_audiobook_tool.speaker_assign.combined_analysis import parse_chunk_reply
from tts_audiobook_tool.speaker_assign.roster import Roster, RosterCharacter


def _character_reply(roster, character, *, speaker="BATTY"):
    return parse_chunk_reply(json.dumps({
        "characters": [character],
        "speakers": {"1": speaker},
    }), roster, {1})


def test_preferred_name_promotes_an_existing_alias_without_rekeying_speaker():
    roster = Roster((RosterCharacter(
        "BATTY", "Batty", aliases=("B-31", "Subject B-31", "SYKORA"), gender="female",
    ),))

    updated, parsed = _character_reply(roster, {
        "id": "BATTY", "name": "Batty", "preferred_name": "Sykora", "aliases": ["Princess Sykora", "Kora"],
    })

    assert parsed.speakers == {1: "BATTY"}
    assert updated.characters == (RosterCharacter(
        "BATTY", "Sykora", aliases=("Batty", "B-31", "Subject B-31", "Princess Sykora", "Kora"), gender="female",
    ),)

    persisted = Roster.from_dict(updated.to_dict())
    later, parsed = _character_reply(persisted, {"id": "BATTY", "name": "Batty"})
    assert later == persisted
    assert parsed.speakers == {1: "BATTY"}


@pytest.mark.parametrize("current_name, preferred_name", [
    ("Olivia Sykora", "Sykora"),
    ("Olivia Sykora", "Batty"),
    ("Olivia Sykora", "the woman"),
    ("Sykora", "Captain"),
])
def test_preferred_name_ignores_shorter_or_generic_labels(current_name, preferred_name):
    roster = Roster((RosterCharacter("BATTY", current_name),))

    updated, parsed = _character_reply(roster, {
        "id": "BATTY", "name": current_name, "preferred_name": preferred_name,
    })

    assert updated == roster
    assert parsed.speakers == {1: "BATTY"}


@pytest.mark.parametrize("other", [
    RosterCharacter("OTHER_CHARACTER", "Sykora"),
    RosterCharacter("OTHER_CHARACTER", "Kit", aliases=("SYKORA",)),
])
def test_preferred_name_cannot_claim_another_characters_name_or_alias(other):
    roster = Roster((RosterCharacter("BATTY", "Batty"), other))

    updated, parsed = _character_reply(roster, {
        "id": "BATTY", "name": "Batty", "preferred_name": "Sykora",
    })

    assert updated == roster
    assert parsed.speakers == {1: "BATTY"}


@pytest.mark.parametrize("preferred_name", ["Sy\x00kora", "Sykora\nKora", "S" * 121], ids=[
    "control-character", "multiline", "too-long",
])
def test_preferred_name_ignores_malformed_values(preferred_name):
    roster = Roster((RosterCharacter("BATTY", "Batty"),))

    updated, parsed = _character_reply(roster, {
        "id": "BATTY", "name": "Batty", "preferred_name": preferred_name, "aliases": ["Kora"],
    })

    assert updated.characters == (RosterCharacter("BATTY", "Batty", aliases=("Kora",)),)
    assert parsed.speakers == {1: "BATTY"}


def test_preferred_name_under_a_retired_id_keeps_user_confirmed_primary_name():
    roster = Roster((RosterCharacter("BATTY", "Batty", merged_ids=("SUBJECT_B31",)),))

    updated, parsed = _character_reply(roster, {
        "id": "SUBJECT_B31", "name": "Batty", "preferred_name": "Sykora",
    }, speaker="SUBJECT_B31")

    assert updated == roster
    assert parsed.speakers == {1: "BATTY"}
