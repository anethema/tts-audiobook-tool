import json
import os
import stat
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from tts_audiobook_tool import web_series_audio_only as audio
from tts_audiobook_tool.web_backend import close_book_session
from tts_audiobook_tool.web_series_samples import (
    WebSeriesSampleError,
    find_series_samples,
    series_sample_review_candidates,
)


def words(sentences):
    result = []
    for line in sentences:
        for word in line.split():
            start = len(result) * 0.8
            result.append(SimpleNamespace(word=word, start=start, end=start + 0.8, probability=0.98))
    return result


def reply(rows):
    return SimpleNamespace(reply=json.dumps({"labels": rows}), error=None, cancelled=False, hit_output_limit=False)


def test_unattributed_and_mixed_passages_are_barriers_in_audio_only_discovery(tmp_path, monkeypatch):
    examples = [
        "Mária stepped through the open kitchen door.",
        "I went to the pier late last night.",
        "Come with me he said as he turned away.",
        "The clock chimed quietly on its shelf.",
    ]
    tokens = words(examples)
    recording = tmp_path / "reading.wav"
    frames = np.arange(round(tokens[-1].end * 24000))
    soundfile.write(recording, np.sin(frames * 0.03) * 0.1, 24000)
    calls = []

    def send(payload):
        ids = json.loads(payload)["target_ids"]
        calls.append(ids)
        return reply([[i, ["NARRATOR", "Mária", "UNKNOWN", "NARRATOR"][i]] for i in ids])

    monkeypatch.setattr(audio, "_sender", lambda *_: send)
    monkeypatch.setattr(audio.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(audio, "transcribe_series", lambda *a: tokens)
    session, source = audio.prepare_audio_only_series_source(
        recording, upload_root=tmp_path, work_dir=tmp_path, review_controls={}
    )
    try:
        assert source.spoken_end is None and source.transcript_only
        assert [c.name for c in session.roster.characters] == ["Mária"]
        refs = find_series_samples(session, source, upload_root=tmp_path, for_review=True)
        assert {r.transcript for r in refs[audio._role_id("Mária")]} == {examples[1]}
        candidates = series_sample_review_candidates(session, refs)
        assert all(c.transcript_only for c in candidates)
        assert any(examples[2] in c.after for c in candidates if c.speaker == "Mária")
        assert {r.transcript for r in refs["NARRATOR"]} == {examples[0], examples[3]}
    finally:
        close_book_session(session)
    monkeypatch.setattr(audio, "_sender", lambda *_: pytest.fail("checkpoint should avoid provider"))
    units, labels = audio.attribute_audio_passages(tokens, review_controls={})
    assert labels == ("NARRATOR", "Mária", None, "NARRATOR")
    assert all(u.usable for u in units)
    assert calls == [[0, 1, 2, 3]]


def test_low_confidence_overlap_invalidates_both_roles_and_ungrounded_names_abstain(tmp_path, monkeypatch):
    tokens = words(["She reached over.", "Here comes Nora.", "I feel rather tired.", "We kept going."])
    tokens[2].end += 0.11
    tokens[-1].probability = 0.1
    calls = []

    def send(prompt):
        ids = json.loads(prompt)["target_ids"]
        calls.append(ids)
        return reply([[i, "Invented Name"] for i in ids])

    monkeypatch.setattr(audio, "_sender", lambda *_: send)
    units, labels = audio.attribute_audio_passages(tokens, review_controls={}, cache_root=tmp_path)
    assert [u.usable for u in units] == [False, False, True, False]
    assert labels == (None,) * 4 and calls == [[2]]


def test_partial_batches_resume_and_cancellation_precedes_provider_call(tmp_path, monkeypatch):
    tokens = words(["A child walked around the corner."] * 3)
    monkeypatch.setattr(audio, "_BATCH", 2)
    calls = []

    def send(prompt):
        ids = json.loads(prompt)["target_ids"]
        calls.append(ids)
        return reply([[i, "NARRATOR"] for i in ids] if ids == [0, 1] else [])

    monkeypatch.setattr(audio, "_sender", lambda *_: send)
    with pytest.raises(WebSeriesSampleError, match="incomplete"):
        audio.attribute_audio_passages(tokens, review_controls={}, cache_root=tmp_path)
    assert calls == [[0, 1], [2], [2]]

    def finish(prompt):
        ids = json.loads(prompt)["target_ids"]
        assert ids == [2]
        return reply([[2, "NARRATOR"]])

    monkeypatch.setattr(audio, "_sender", lambda *_: finish)
    _, labels = audio.attribute_audio_passages(tokens, review_controls={}, cache_root=tmp_path)
    assert labels == ("NARRATOR",) * 3
    cancel = Event()
    cancel.set()
    with pytest.raises(WebSeriesSampleError, match="stopped"):
        audio.attribute_audio_passages(tokens, review_controls={}, cache_root=tmp_path, cancel_event=cancel)


def test_remote_attribution_honors_concurrency_cap_and_repairs_invalid_cached_names(tmp_path, monkeypatch):
    from threading import Barrier

    monkeypatch.setattr(audio, "_BATCH", 1)
    tokens = words(["The forest darkened.", "She ran home.", "Morning dawned."])
    barrier = Barrier(3, timeout=5)

    def parallel_send(payload):
        [i] = json.loads(payload)["target_ids"]
        barrier.wait()
        return reply([[i, "NARRATOR"]])

    monkeypatch.setattr(audio, "_sender", lambda *_: parallel_send)
    cfg = {"concurrency": 50}
    _, labels = audio.attribute_audio_passages(tokens, review_controls=cfg, cache_root=tmp_path)
    assert labels == ("NARRATOR",) * 3
    cache = next(tmp_path.glob("*/1.json"))
    cache.write_text('["Invented role"]')

    def repair(payload):
        assert json.loads(payload)["target_ids"] == [1]
        return reply([[1, "UNKNOWN"]])

    monkeypatch.setattr(audio, "_sender", lambda *_: repair)
    _, fixed = audio.attribute_audio_passages(tokens, review_controls=cfg, cache_root=tmp_path)
    assert fixed == ("NARRATOR", None, "NARRATOR")


def test_nested_timestamp_overlap_and_nonfinite_words_abstain():
    tokens = words(["One word.", "Another utterance.", "Yet another.", "Quite safe.", "Late outlier."])
    tokens[0].end = tokens[5].end
    tokens[-1].start = float("nan")
    units = audio._passages(tokens)
    assert not any(unit.usable for unit in units[:3])
    assert not units[-1].usable


@pytest.mark.parametrize("proposed", ["She", "THE MAN", "unknown female", "Speaker 2"])
def test_role_mentions_cannot_turn_pronouns_or_placeholders_into_named_voices(proposed):
    assert audio._safe_label(proposed, "The man said she heard an unknown female, Speaker 2.") is None

@pytest.mark.skipif(os.name != "posix", reason="POSIX cache permissions")
def test_legacy_owned_default_cache_reuses_saved_labels_after_hardening(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.Path, "home", lambda: tmp_path)
    tokens = words(["The lights came on."])
    monkeypatch.setattr(audio, "_sender", lambda *_: lambda prompt: reply([[0, "NARRATOR"]]))
    _, previous = audio.attribute_audio_passages(tokens, review_controls={})
    root = tmp_path / ".local/share/tts-audiobook-tool/series-audio-speakers"
    directory, = root.iterdir()
    for path in (root, directory):
        path.chmod(0o755)
    monkeypatch.setattr(audio, "_sender", lambda *_: pytest.fail("Existing checkpoint must survive migration"))
    _, current = audio.attribute_audio_passages(tokens, review_controls={})
    assert previous == current == ("NARRATOR",)
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o700 for path in (root, directory))


@pytest.mark.skipif(os.name != "posix", reason="POSIX cache permissions")
def test_cache_hardening_refuses_links_nonowners_shared_writers_and_explicit_dirs(tmp_path, monkeypatch):
    shared = tmp_path / "existing"
    shared.mkdir(mode=0o755)
    shared.chmod(0o755)
    link = tmp_path / "link"
    link.symlink_to(shared, target_is_directory=True)
    with pytest.raises(WebSeriesSampleError):
        audio._ensure_private_cache(link, migrate=True)
    with pytest.raises(WebSeriesSampleError):
        audio._ensure_private_cache(shared, migrate=False)
    assert stat.S_IMODE(shared.stat().st_mode) == 0o755
    with monkeypatch.context() as m:
        m.setattr(audio.os, "getuid", lambda: shared.stat().st_uid + 1)
        with pytest.raises(WebSeriesSampleError):
            audio._ensure_private_cache(shared, migrate=True)
    shared.chmod(0o775)
    with pytest.raises(WebSeriesSampleError):
        audio._ensure_private_cache(shared, migrate=True)
    assert stat.S_IMODE(shared.stat().st_mode) == 0o775
