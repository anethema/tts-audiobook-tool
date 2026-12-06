import base64
from concurrent.futures import ThreadPoolExecutor
import io
import os
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from threading import Barrier
import zlib

import pytest

from tts_audiobook_tool import runpod_bootstrap, runpod_deployment
from tts_audiobook_tool.runpod_deployment import worker_template


@pytest.mark.parametrize("source_commit,source_hash,release", [
    pytest.param(
        "11cf75e1f121f87f1b9a408c50fe92dda3913812",
        "fcf5a08ea3183418a84eb5a520b314dd32f222fce348758ecb6e871cbd823ad0",
        "c890412a056374383523f39c31897080a2374d90ecadd2a4732268016c3dcfb6",
        id="local-runtime",
    ),
    pytest.param(
        "9ad84b128135e5a664c6b809a87bc3ac7daf0d4d",
        "1a6accd3a2b884ff034fccd80def8e59ce822f9ac7a001af7595c24674f3cda0",
        "dfdc591901748ad3012d1327955798b72af0a70b3ec840b9497a3ba57fcc0ff7",
        id="aac-checkpoints",
    ),
])
def test_worker_release_stays_upgradeable_after_source_pin_changes(monkeypatch, source_commit, source_hash, release):
    monkeypatch.setattr(runpod_deployment, "_worker_command", runpod_deployment._worker_command.__wrapped__)
    with monkeypatch.context() as deployed:
        deployed.setattr(runpod_deployment, "_SOURCE_COMMIT", source_commit)
        deployed.setattr(runpod_deployment, "_SOURCE_HASH", source_hash)
        endpoint = worker_template("Audiobook")
        assert runpod_deployment.matches_worker_release(endpoint)
        assert not runpod_deployment.matches_legacy_worker_release(endpoint)

    assert endpoint["cmd"][-1] == release
    monkeypatch.setattr(runpod_deployment, "_SOURCE_COMMIT", "1" * 40)
    monkeypatch.setattr(runpod_deployment, "_SOURCE_HASH", "2" * 64)
    assert not runpod_deployment.matches_worker_release(endpoint)
    assert runpod_deployment.matches_legacy_worker_release(endpoint)

    command = endpoint["cmd"]
    changed = base64.b64encode(zlib.compress(b"# Altered bootstrap")).decode()
    for tampered in ([changed, *command[1:]], [command[0], "1" * 40, *command[2:]],
                     [*command[:2], "2" * 64, command[-1]]):
        assert not runpod_deployment.matches_legacy_worker_release({**endpoint, "cmd": tampered})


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
    pending = tmp_path / ".ubuntu-packages.partial"
    pending.mkdir()
    (pending / "stale.deb").touch()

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
    assert not pending.exists()


@pytest.mark.skipif(os.name != "posix", reason="The Runpod worker runs on Linux")
def test_worker_recovers_interrupted_install_and_reuses_cache(monkeypatch, tmp_path):
    _, commit, source_hash, release = worker_template("Audiobook")["cmd"]
    volume = tmp_path / "volume"
    volume.mkdir()
    runtime_root = tmp_path / "container"
    runtime = runtime_root / release
    shared = volume / ".audiobook-worker-cache" / release
    shared.mkdir(parents=True)
    (shared / ".runtime.tar.gz.partial").write_bytes(b"interrupted publication")
    monkeypatch.setattr(sys, "argv", ["-c", commit, source_hash, release])
    monkeypatch.setattr(Path, "is_mount", lambda path: path == volume)
    monkeypatch.setattr(runpod_bootstrap, "_RUNTIME_ROOT", runtime_root)
    monkeypatch.setenv("RUNPOD_VOLUME_PATH", str(volume))
    monkeypatch.chdir(tmp_path)
    calls = []
    launches = []
    native_installs = []

    def install(directory, revision, checksum):
        assert directory == runtime
        assert (revision, checksum) == (commit, source_hash)
        assert not list(directory.iterdir())
        calls.append(directory)
        (directory / "source").mkdir()
        if len(calls) == 1:
            raise RuntimeError("worker interrupted")
        subprocess.run([sys.executable, "-m", "venv", "--symlinks", "--without-pip", str(runtime / "venv")],
                       check=True, timeout=60)
        python = runtime / "venv/bin/python"
        smoke_script = runtime / "venv/bin/smoke"
        smoke_script.write_text(f"#!{python}\nimport sys; print(sys.prefix)\n", encoding="utf-8")
        smoke_script.chmod(0o755)

    def launch(program, args):
        launches.append((program, args))
        assert subprocess.check_output([str(runtime / "venv/bin/smoke")], text=True).strip() == str(runtime / "venv")
        assert (runtime / runpod_bootstrap._BASE_PYTHON_MEMBER).readlink() == runpod_bootstrap._BASE_PYTHON

    def native_audio(directory, *, prepare=False):
        assert directory == shared
        native_installs.append(prepare)

    monkeypatch.setattr(runpod_bootstrap, "_install", install)
    monkeypatch.setattr(runpod_bootstrap, "_native_audio", native_audio)
    monkeypatch.setattr(os, "execv", launch)

    with pytest.raises(RuntimeError, match="worker interrupted"):
        runpod_bootstrap.main()
    assert not runtime.exists()
    assert not (shared / "runtime.tar.gz").exists()
    assert not (shared / ".runtime.tar.gz.partial").exists()

    runpod_bootstrap.main()
    monkeypatch.chdir(tmp_path)
    shutil.rmtree(runtime)  # A fresh container mounts the same shared cache.
    runpod_bootstrap.main()
    runpod_bootstrap.main()

    assert len(calls) == 2
    assert native_installs == [True, True, False, False]
    assert (runtime / ".ready").is_file()
    assert sorted(path.name for path in shared.iterdir()) == ["runtime.tar.gz"]
    assert len(launches) == 3 and all(launch == launches[0] for launch in launches)
    assert launches[0][1][-2:] == ["-m", "tts_audiobook_tool.runpod_worker"]


@pytest.mark.skipif(os.name != "posix", reason="The Runpod worker runs on Linux")
def test_concurrent_workers_publish_shared_cache_once(monkeypatch, tmp_path):
    cache = tmp_path / "shared"
    cache.mkdir()
    runtimes = [tmp_path / container / ("a" * 64) for container in ("container-1", "container-2")]
    for runtime in runtimes:
        runtime.parent.mkdir()
    workers_started = Barrier(2, timeout=5)
    builds = []

    def install(runtime, commit, checksum):
        builds.append(runtime)
        (runtime / "source").mkdir()
        (runtime / "source/module.py").write_text("# worker", encoding="utf-8")
        interpreter = runtime / runpod_bootstrap._BASE_PYTHON_MEMBER
        interpreter.parent.mkdir(parents=True)
        interpreter.symlink_to(runpod_bootstrap._BASE_PYTHON)

    def prepare(runtime):
        workers_started.wait()
        runpod_bootstrap._prepare_runtime(runtime, cache, "commit", "checksum")

    monkeypatch.setattr(runpod_bootstrap, "_install", install)
    monkeypatch.setattr(runpod_bootstrap, "_native_audio", lambda *args, **kwargs: None)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(prepare, runtime) for runtime in runtimes]
        for future in futures:
            future.result(timeout=10)

    assert len(builds) == 1
    for runtime in runtimes:
        assert (runtime / ".ready").is_file()
        assert (runtime / "source/module.py").read_text(encoding="utf-8") == "# worker"


def test_worker_rejects_unsafe_release_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["-c", "commit", "checksum", "../escape"])
    monkeypatch.setattr(runpod_bootstrap, "_RUNTIME_ROOT", tmp_path / "container")
    monkeypatch.setenv("RUNPOD_VOLUME_PATH", str(tmp_path))
    with pytest.raises(ValueError, match="release must be a SHA-256 digest"):
        runpod_bootstrap.main()
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name != "posix", reason="The Runpod worker runs on Linux")
def test_worker_archive_rejects_paths_outside_runtime(tmp_path):
    cached_archive = tmp_path / "runtime.tar.gz"
    with tarfile.open(cached_archive, "w:gz") as archive:
        outside_link = tarfile.TarInfo("venv/bin/outside")
        outside_link.type = tarfile.SYMTYPE
        outside_link.linkname = "../../../../outside"
        archive.addfile(outside_link)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    with pytest.raises(tarfile.LinkOutsideDestinationError):
        runpod_bootstrap._restore_runtime(runtime, cached_archive)
    assert not (runtime / "venv/bin/outside").is_symlink()
