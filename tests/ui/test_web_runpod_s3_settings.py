from base64 import b64encode
from getpass import GetPassWarning
import warnings

import pytest

from tts_audiobook_tool import web_api_keys, web_runpod_s3_settings as settings
from tts_audiobook_tool.web_runpod_client import RunpodError


@pytest.fixture
def key_store(tmp_path, monkeypatch):
    directory = tmp_path / "keys"
    monkeypatch.setattr(web_api_keys, "_storage_directory", lambda: directory)
    plaintexts = {}

    def dpapi(method, digest, data):
        if method == "Protect":
            ciphertext = f"protected key {len(plaintexts)}".encode("ascii")
            plaintexts[digest, ciphertext] = data
            return ciphertext
        return plaintexts[digest, data]

    monkeypatch.setattr(web_api_keys, "_run_dpapi", dpapi)
    return directory


def test_s3_pair_has_separate_endpoint_scoped_storage(key_store):
    endpoint = "render-endpoint"
    api_url = f"https://api.runpod.ai/v2/{endpoint}/health"
    initial = "synthetic-access", "synthetic/S3+secret=="
    later = "new-access", "new-secret+value"
    web_api_keys.save_api_key(api_url, "queue-key", namespace="runpod")

    assert settings.load_s3_credentials(endpoint) is None
    assert settings.save_s3_credentials(endpoint, *initial)
    assert settings.load_s3_credentials(endpoint) == initial
    assert settings.load_s3_credentials("other-endpoint") is None
    assert sorted(path.read_bytes() for path in key_store.iterdir()) == [b"protected key 0", b"protected key 1"]

    assert settings.save_s3_credentials(endpoint, " ", None) is False
    with pytest.raises(RunpodError, match="both"):
        settings.save_s3_credentials(endpoint, "", later[1])
    assert settings.load_s3_credentials(endpoint) == initial

    assert settings.save_s3_credentials(endpoint, *later)
    assert settings.load_s3_credentials(endpoint) == later
    settings.forget_s3_credentials(endpoint)
    assert settings.load_s3_credentials(endpoint) is None
    assert web_api_keys.load_api_key(api_url, namespace="runpod") == "queue-key"


def test_corrupt_s3_pair_surfaces_safe_message(key_store):
    endpoint = "render-endpoint"
    malformed = "malformed fixture secret"
    payload = b64encode(malformed.encode("ascii")).decode("ascii")
    web_api_keys.save_api_key(f"https://api.runpod.ai/v2/{endpoint}/health", payload, namespace="runpod-s3")

    with pytest.raises(web_api_keys.StoredApiKeyError) as error:
        settings.load_s3_credentials(endpoint)
    assert malformed not in str(error.value)


def test_cli_prompts_silently_and_supports_forget(key_store, monkeypatch, capsys):
    endpoint = "render-endpoint"
    pair = "fixture-access", "fixture-s3-secret"
    responses = iter(pair)
    prompts = []

    def prompt(text):
        prompts.append(text)
        return next(responses)

    monkeypatch.setattr(settings, "getpass", prompt)
    assert settings.main(["--endpoint", endpoint]) == 0
    assert settings.load_s3_credentials(endpoint) == pair
    assert len(prompts) == 2
    output = capsys.readouterr()
    assert "saved" in output.out and all(value not in output.out + output.err for value in pair)

    assert settings.main(["--endpoint", endpoint, "--forget"]) == 0
    assert settings.load_s3_credentials(endpoint) is None
    assert len(prompts) == 2


def test_cli_rejects_echoing_terminal(key_store, monkeypatch, capsys):
    def prompt(_text):
        warnings.warn("getpass would fall back to echoed input", GetPassWarning)
        pytest.fail("getpass continued after the missing terminal warning")

    monkeypatch.setattr(settings, "getpass", prompt)
    assert settings.main(["--endpoint", "render-endpoint"]) == 1
    assert "interactive terminal" in capsys.readouterr().err
    assert not key_store.exists()
