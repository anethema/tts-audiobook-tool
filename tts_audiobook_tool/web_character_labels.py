"""Character names for browser controls."""
from collections.abc import Iterable

from tts_audiobook_tool.speaker_assign.roster import name_key


def character_alias_label(name: str, aliases: Iterable[str]) -> str:
    seen = {"", name_key(name)}
    distinct_aliases = []
    for alias in aliases:
        key = name_key(alias)
        if key not in seen:
            distinct_aliases.append(alias.strip())
            seen.add(key)
    return f"{name} [{', '.join(distinct_aliases)}]" if distinct_aliases else name
