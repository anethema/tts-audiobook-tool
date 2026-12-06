"""Set up the audiobook worker on Runpod's Linux PyTorch image."""
from __future__ import annotations

from contextlib import contextmanager
from ctypes import CDLL
import gzip
from hashlib import file_digest, sha256
from importlib.metadata import version
from io import BytesIO
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen


_RUNTIME_ROOT = Path("/opt/audiobook-workers")
_BASE_PYTHON = Path(sys._base_executable)
_BASE_PYTHON_MEMBER = f"venv/bin/{_BASE_PYTHON.name}"
_RUNTIME_ARCHIVE = "runtime.tar.gz"
_PENDING_RUNTIME_ARCHIVE = ".runtime.tar.gz.partial"
_ARCHIVE_BUFFER_SIZE = 1024 * 1024
_REQUIREMENTS = ("requirements-breeze.txt", "requirements-gradio.txt")
_IMAGE_PACKAGES = {"torch": "2.8.0+cu128", "torchaudio": "2.8.0+cu128", "torchvision": "0.23.0+cu128"}
_BOOTSTRAP_CHECK = (
    "import ctranslate2, runpod; "
    "from tts_audiobook_tool.tts_models.breeze_model import BreezeModel; "
    "from tts_audiobook_tool.web_render import _detect_model; "
    "assert _detect_model().id == BreezeModel.INFO.id"
)


def _download_source(directory: Path, commit: str, expected_hash: str) -> Path:
    url = f"https://codeload.github.com/anethema/tts-audiobook-tool/tar.gz/{commit}"
    maximum_bytes = 16 * 1024 * 1024
    with urlopen(url, timeout=30) as response:
        data = response.read(maximum_bytes + 1)
    if len(data) > maximum_bytes:
        raise ValueError("The audiobook worker archive exceeds its download limit.")

    prefix = f"tts-audiobook-tool-{commit}/"
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as archive:
        files = {}
        for member in archive:
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            name = member.name.removeprefix(prefix)
            if name in _REQUIREMENTS or name.startswith("tts_audiobook_tool/"):
                files[name] = member

        # Hash names and contents so GitHub can change tar or gzip metadata.
        checksum = sha256()
        for name, member in sorted(files.items()):
            with archive.extractfile(member) as source:
                checksum.update(f"{name}\0{file_digest(source, 'sha256').hexdigest()}\n".encode())
        if checksum.hexdigest() != expected_hash:
            raise ValueError("The audiobook worker source does not match its release checksum.")
        archive.extractall(directory, files.values(), filter="data")
    return directory / prefix.rstrip("/")


def _native_audio_ready() -> bool:
    try:
        CDLL("libportaudio.so.2")
    except OSError:
        return False
    return shutil.which("sox") is not None


def _native_audio(directory: Path, *, prepare: bool = False) -> None:
    if _native_audio_ready():
        return
    bundles = directory / "ubuntu-packages"
    apt = ["apt-get", "-o", "Dir::Etc::SourceList=/etc/apt/sources.list.d/ubuntu.sources",
           "-o", "Dir::Etc::SourceParts=-", "-o", "Acquire::Retries=2", "-o", "Acquire::http::Timeout=20",
           "-o", "Acquire::https::Timeout=20"]
    if prepare and not bundles.is_dir():
        print("Downloading the worker's native audio packages.")
        pending = directory / ".ubuntu-packages.partial"
        if pending.exists():
            shutil.rmtree(pending)
        pending.mkdir()
        try:
            with TemporaryDirectory() as temporary:
                downloads = Path(temporary)
                downloads.chmod(0o755)
                subprocess.run([*apt, "update", "-qq"], check=True, timeout=75)
                subprocess.run([
                    *apt, "-o", f"Dir::Cache::archives={downloads}", "install", "-y", "--no-install-recommends",
                    "--download-only", "sox", "libportaudio2",
                ], check=True, timeout=75)
                packages = list(downloads.glob("*.deb"))
                if not packages:
                    raise RuntimeError("The worker's native audio package download was empty.")
                for package in packages:
                    shutil.copyfile(package, pending / package.name)
            pending.rename(bundles)
        finally:
            if pending.exists():
                shutil.rmtree(pending)

    packages = sorted(map(str, bundles.glob("*.deb")))
    if packages:
        subprocess.run(["dpkg", "--install", *packages], check=True, timeout=60)
    if not _native_audio_ready():
        raise RuntimeError("The worker could not load SoX and PortAudio from its native audio packages.")


def _install(directory: Path, commit: str, source_hash: str) -> None:
    for package, required in _IMAGE_PACKAGES.items():
        if version(package) != required:
            raise RuntimeError(f"The Runpod base image must provide {package}=={required}.")

    source = _download_source(directory, commit, source_hash)
    source.rename(directory / "source")
    source = directory / "source"
    venv = directory / "venv"
    subprocess.run([str(_BASE_PYTHON), "-m", "venv", "--symlinks", "--system-site-packages", str(venv)],
                   check=True, timeout=60)
    python = str(venv / "bin" / "python")
    with TemporaryDirectory(dir=directory) as temporary:
        constraints = Path(temporary) / "image-packages.txt"
        constraints.write_text("".join(f"{package}=={pin}\n" for package, pin in _IMAGE_PACKAGES.items()),
                               encoding="utf-8")
        subprocess.run([
            python, "-m", "pip", "--isolated", "install", "--disable-pip-version-check", "--no-input",
            "--no-cache-dir", "--no-compile", "--timeout", "30", "--retries", "2",
            "--constraint", str(constraints), "-r", _REQUIREMENTS[0], "-r", _REQUIREMENTS[1],
            "runpod==1.10.0", "filelock==3.25.2",
        ], cwd=source, env={**os.environ, "TMPDIR": temporary}, check=True, timeout=540)
    subprocess.run([python, "-c", _BOOTSTRAP_CHECK], cwd=source, check=True, timeout=60)


def _archive_member(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
    # Recreate the base interpreter link after extraction. Other links must pass
    # tarfile's data filter, which rejects links outside the runtime directory.
    if member.name == _BASE_PYTHON_MEMBER:
        if not member.issym() or member.linkname != str(_BASE_PYTHON):
            raise RuntimeError("The worker virtual environment links to an unexpected base interpreter.")
        return None
    return member


def _publish_runtime(runtime: Path, destination: Path) -> None:
    pending = destination.with_name(_PENDING_RUNTIME_ARCHIVE)
    try:
        with pending.open("xb") as output:
            with gzip.GzipFile(fileobj=output, mode="wb", compresslevel=1) as compressed:
                with tarfile.open(fileobj=compressed, mode="w|", bufsize=_ARCHIVE_BUFFER_SIZE,
                                  copybufsize=_ARCHIVE_BUFFER_SIZE) as archive:
                    for name in ("source", "venv"):
                        archive.add(runtime / name, arcname=name, filter=_archive_member)
            output.flush()
            os.fsync(output.fileno())
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)


def _restore_runtime(runtime: Path, cached_archive: Path) -> None:
    with gzip.open(cached_archive, mode="rb") as compressed:
        with tarfile.open(fileobj=compressed, mode="r|", bufsize=_ARCHIVE_BUFFER_SIZE,
                          copybufsize=_ARCHIVE_BUFFER_SIZE) as archive:
            archive.extractall(runtime, filter="data")
        # Read through the gzip trailer to check for a truncated or corrupt cache.
        while compressed.read(_ARCHIVE_BUFFER_SIZE):
            pass
    (runtime / _BASE_PYTHON_MEMBER).symlink_to(_BASE_PYTHON)


@contextmanager
def _release_lock(path: Path):
    import fcntl

    with path.open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _prepare_runtime(runtime: Path, cache: Path, commit: str, source_hash: str) -> None:
    shared = cache / runtime.name
    cached_archive = shared / _RUNTIME_ARCHIVE
    ready = runtime / ".ready"
    with _release_lock(runtime.with_suffix(".lock")):
        if ready.is_file():
            _native_audio(shared)
            return
        if runtime.exists():
            shutil.rmtree(runtime)
        runtime.mkdir(mode=0o700)
        try:
            with _release_lock(shared.with_suffix(".lock")):
                cold = not cached_archive.is_file()
                if cold:
                    shared.mkdir(mode=0o700, exist_ok=True)
                    (shared / _PENDING_RUNTIME_ARCHIVE).unlink(missing_ok=True)
                    print("Building the audiobook worker on container-local storage.")
                    _native_audio(shared, prepare=True)
                    _install(runtime, commit, source_hash)
                    print("Caching the audiobook worker on the Network Volume.")
                    _publish_runtime(runtime, cached_archive)
            if not cold:
                print("Restoring the audiobook worker on container-local storage.")
                _native_audio(shared)
                _restore_runtime(runtime, cached_archive)
            ready.touch(exist_ok=False)
        except BaseException:
            shutil.rmtree(runtime)
            raise


def main() -> None:
    commit, source_hash, release = sys.argv[1:4]
    if re.fullmatch(r"[0-9a-f]{64}", release) is None:
        raise ValueError("The audiobook worker release must be a SHA-256 digest.")
    volume = Path(os.environ.get("RUNPOD_VOLUME_PATH", "/runpod-volume"))
    if not volume.is_mount():
        raise RuntimeError("Attach the audiobook worker Network Volume at /runpod-volume.")
    cache = volume / ".audiobook-worker-cache"
    cache.mkdir(mode=0o700, exist_ok=True)
    _RUNTIME_ROOT.mkdir(mode=0o700, exist_ok=True)
    directory = _RUNTIME_ROOT / release
    _prepare_runtime(directory, cache, commit, source_hash)

    os.chdir(directory / "source")
    python = str(directory / "venv" / "bin" / "python")
    print("Starting the audiobook worker.")
    os.execv(python, [python, "-u", "-m", "tts_audiobook_tool.runpod_worker"])


if __name__ == "__main__":
    main()
