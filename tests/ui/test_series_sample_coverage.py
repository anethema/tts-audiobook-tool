from types import SimpleNamespace

from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.web_series_samples import _MAX_CHECKS_PER_ROLE, _Span, _probe_pool


def test_side_character_in_two_short_scenes_uses_full_probe_budget():
    spans = []
    options = []
    for index in range(90):
        start = 5 * index + (36000 if index >= 45 else 0)
        phrase = TimedPhrase(str(index), start, start + 3)
        spans.append(_Span(phrase, "MARA", index, index + 1, index, index, 0))
        options.append((1.0, index, index))
    primary, backup = _probe_pool(spans, options, SimpleNamespace(penalty=lambda *_: 0), 1.8, 20)
    indices = {i for _, i, _ in [*primary, *backup]}
    assert len(indices) == _MAX_CHECKS_PER_ROLE
    assert sum(i < 45 for i in indices) >= 20
    assert sum(i >= 45 for i in indices) >= 20
