from array import array
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import wave

import pytest

from tts_audiobook_tool import web_series_transcription as transcription
from tts_audiobook_tool.app_types import ConcreteWord, SttConfig, SttVariant
from tts_audiobook_tool.web_runtime_settings import WebRuntimeSettings
from tts_audiobook_tool.web_tools import WebToolsError


@pytest.fixture
def book_audio(tmp_path, monkeypatch):
    source = tmp_path / "original.wav"
    cache = tmp_path / "checkpoint"
    with wave.open(str(source), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        for second in range(7):
            audio.writeframes(array("h", [second * 1000]).tobytes() * 16000)
    monkeypatch.setattr(transcription, "_checkpoint_root", lambda: cache)
    monkeypatch.setattr(transcription.alignment, "TRANSCRIBE_CHUNK_SECONDS", 3)
    monkeypatch.setattr(transcription.alignment, "TRANSCRIBE_OVERLAP_SECONDS", 1)
    return source, cache


def test_resumes_complete_windows_recovers_corruption_and_reuses_identical_upload(book_audio, tmp_path, monkeypatch):
    source, cache = book_audio
    model = transcription._WhisperModel(tmp_path / "snapshot", "test-whisper", SttConfig.CPU_INT8FLOAT32, False, "test")
    monkeypatch.setattr(transcription, "_configured_model", lambda: model)
    calls = []
    windows = {
        0: [(0.2, "first"), (2.4, "overlap")],
        2: [(0.4, "overlap"), (1.5, "middle"), (2.4, "seam")],
        4: [(0.4, "seam"), (1.5, "last"), (2.4, "finish")],
    }

    class Whisper:
        supported_languages = ("en", "fr")

        def transcribe(self, window, *, language, word_timestamps):
            assert word_timestamps
            start = round(float(window[0]) * 32768 / 1000)
            calls.append((language, start))
            return [SimpleNamespace(words=[ConcreteWord(time, time + 0.2, word, 0.99)
                                           for time, word in windows[start]])], None

    monkeypatch.setattr(transcription._WhisperModel, "open", lambda *_: Whisper())
    stopped = Event()
    with pytest.raises(WebToolsError, match="Stopped"):
        transcription.transcribe_series(source, "en", stopped, None, lambda *_: stopped.set())
    assert calls == [("en", 0)]
    [checkpoint] = list(cache.iterdir())
    assert (checkpoint / "000000.json").exists()
    assert not (checkpoint / "complete.json").exists()

    renamed = tmp_path / "renamed.wav"
    renamed.write_bytes(source.read_bytes())
    progress = []
    result = transcription.transcribe_series(renamed, "en", None, progress.append, None)
    expected = ["first", "overlap", "middle", "seam", "last", "finish"]
    assert [word.word for word in result] == expected
    assert calls == [("en", 0), ("en", 2), ("en", 4)]
    assert any("Resuming" in item for item in progress)

    calls.clear()
    repeated = transcription.transcribe_series(source, "en", None, progress.append, None)
    assert [word.word for word in repeated] == expected
    assert calls == []
    assert any("Reusing" in item for item in progress)

    (checkpoint / "000001.json").write_text("{incomplete", encoding="utf-8")
    repaired = transcription.transcribe_series(source, "en", None, None, None)
    assert [word.word for word in repaired] == expected
    assert calls == [("en", 2)]

    calls.clear()
    transcription.transcribe_series(source, "fr", None, None, None)
    assert calls == [("fr", 0), ("fr", 2), ("fr", 4)]


def test_uses_saved_whisper_preferences_and_falls_back_to_cpu(book_audio, tmp_path, monkeypatch):
    source, _ = book_audio
    snapshot = tmp_path / "model-snapshot"
    snapshot.mkdir()
    for name in ("model.bin", "config.json", "tokenizer.json"):
        (snapshot / name).touch()
    monkeypatch.setattr(transcription.Stt, "should_use_mlx_whisper", lambda: False)
    monkeypatch.setattr(transcription.GpuCapsUtil, "has_ctranslate2_float16_gpu", lambda: True)
    preferences = WebRuntimeSettings(whisper_variant=SttVariant.LARGE_V3.id, whisper_device=SttConfig.CUDA_FLOAT16.id)
    monkeypatch.setattr(transcription, "load_runtime_settings", lambda: preferences)
    pytest.importorskip("faster_whisper")
    from faster_whisper import utils

    def local_model(variant, *, local_files_only):
        assert variant == SttVariant.LARGE_V3.id and local_files_only
        return str(snapshot)

    opened = []

    class Whisper:
        supported_languages = ("en",)

        def __init__(self, path, *, device, compute_type, cpu_threads):
            assert Path(path) == snapshot
            opened.append((device, compute_type))
            self.device = device

        def transcribe(self, _window, **_):
            if self.device == "cuda":
                raise RuntimeError("test CUDA failure")
            return [], None

    monkeypatch.setattr(utils, "download_model", local_model)
    monkeypatch.setattr(transcription, "FasterWhisperAdapter", Whisper)
    progress = []
    assert transcription.transcribe_series(source, "en", None, progress.append, None) == []
    assert opened == [("cuda", "float16"), ("cpu", "int8_float32")]
    assert any("Retrying this window on the CPU" in message for message in progress)
