import io
import os
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from tts_audiobook_tool import runpod_bootstrap
from tts_audiobook_tool.runpod_deployment import worker_template


def test_worker_source_checksum_covers_extracted_files(monkeypatch, tmp_path):
    _, commit, _, _ = worker_template("Audiobook")["cmd"]
    files = {"requirements-breeze.txt": b"breeze\n", "tts_audiobook_tool/runpod_worker.py": b"# worker\n"}
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        for name, body in files.items():
            member = tarfile.TarInfo(f"tts-audiobook-tool-{commit}/{name}")
            member.size = len(body)
            archive.addfile(member, io.BytesIO(body))
    monkeypatch.setattr(runpod_bootstrap, "urlopen", lambda *args, **kwargs: io.BytesIO(payload.getvalue()))
    with pytest.raises(ValueError, match="release checksum"):
        runpod_bootstrap._download_source(tmp_path, commit, "0" * 64)
    assert not list(tmp_path.iterdir())

    checksum = sha256()
    for name, body in sorted(files.items()):
        checksum.update(f"{name}\0{sha256(body).hexdigest()}\n".encode())
    source = runpod_bootstrap._download_source(tmp_path, commit, checksum.hexdigest())
    assert {name: (source / name).read_bytes() for name in files} == files


def test_warm_worker_installs_native_packages_without_downloading(monkeypatch, tmp_path):
    bundles = tmp_path / "ubuntu-packages"
    bundles.mkdir()
    sox = bundles / "sox.deb"
    portaudio = bundles / "libportaudio2.deb"
    sox.touch()
    portaudio.touch()
    readiness = iter((False, True))
    monkeypatch.setattr(runpod_bootstrap, "_native_audio_ready", lambda: next(readiness))
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: commands.append(command))

    runpod_bootstrap._native_audio(tmp_path)

    assert commands == [["dpkg", "--install", str(portaudio), str(sox)]]


def test_cold_worker_caches_native_packages_then_installs_offline(monkeypatch, tmp_path):
    readiness = iter((False, True))
    monkeypatch.setattr(runpod_bootstrap, "_native_audio_ready", lambda: next(readiness))
    commands = []
    packages = {"sox.deb": b"sox", "libportaudio2.deb": b"portaudio"}

    def run(command, **kwargs):
        commands.append(command)
        if "--download-only" in command:
            archive_option = next(option for option in command if option.startswith("Dir::Cache::archives="))
            downloads = Path(archive_option.split("=", 1)[1])
            for name, content in packages.items():
                (downloads / name).write_bytes(content)

    monkeypatch.setattr(subprocess, "run", run)

    runpod_bootstrap._native_audio(tmp_path, prepare=True)

    bundles = tmp_path / "ubuntu-packages"
    update, download, install = commands
    assert update[0] == download[0] == "apt-get"
    assert update[-2:] == ["update", "-qq"]
    assert download[-3:] == ["--download-only", "sox", "libportaudio2"]
    assert {path.name: path.read_bytes() for path in bundles.iterdir()} == packages
    assert install == ["dpkg", "--install", *(str(bundles / name) for name in sorted(packages))]


@pytest.mark.skipif(os.name != "posix", reason="The Runpod worker runs on Linux")
def test_worker_recovers_interrupted_install_and_reuses_cache(monkeypatch, tmp_path):
    _, commit, source_hash, release = worker_template("Audiobook")["cmd"]
    monkeypatch.setattr(sys, "argv", ["-c", commit, source_hash, release])
    monkeypatch.setattr(Path, "is_mount", lambda path: path == tmp_path)
    monkeypatch.setenv("RUNPOD_VOLUME_PATH", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    calls = []
    launches = []

    def install(directory, revision, checksum):
        assert (revision, checksum) == (commit, source_hash)
        assert not list(directory.iterdir())
        calls.append(directory)
        (directory / "source").mkdir()
        if len(calls) == 1:
            raise RuntimeError("worker interrupted")

    monkeypatch.setattr(runpod_bootstrap, "_install", install)
    monkeypatch.setattr(runpod_bootstrap, "_native_audio", lambda *args, **kwargs: None)
    monkeypatch.setattr(os, "execv", lambda program, args: launches.append((program, args)))

    with pytest.raises(RuntimeError, match="worker interrupted"):
        runpod_bootstrap.main()
    runpod_bootstrap.main()
    runpod_bootstrap.main()

    assert len(calls) == 2
    assert (calls[-1] / ".ready").is_file()
    assert len(launches) == 2
    assert launches[0] == launches[1]
    assert launches[0][1][-2:] == ["-m", "tts_audiobook_tool.runpod_worker"]
