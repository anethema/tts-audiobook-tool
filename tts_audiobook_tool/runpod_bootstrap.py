"""Set up the audiobook worker on Runpod's Linux PyTorch image."""
from __future__ import annotations

from ctypes import CDLL
from hashlib import file_digest, sha256
from importlib.metadata import version
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen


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
    if prepare:
        print("Downloading the worker's native audio packages.")
        bundles.mkdir()
        with TemporaryDirectory() as temporary:
            downloads = Path(temporary)
            downloads.chmod(0o755)
            subprocess.run([*apt, "update", "-qq"], check=True, timeout=75)
            subprocess.run([
                *apt, "-o", f"Dir::Cache::archives={downloads}", "install", "-y", "--no-install-recommends",
                "--download-only", "sox", "libportaudio2",
            ], check=True, timeout=75)
            for package in downloads.glob("*.deb"):
                shutil.copyfile(package, bundles / package.name)

    packages = sorted(map(str, bundles.glob("*.deb")))
    if packages:
        subprocess.run([*apt, "install", "-y", "--no-download", "--no-install-recommends", *packages],
                       check=True, timeout=60)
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
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)],
                   check=True, timeout=60)
    python = str(venv / "bin" / "python")
    constraints = directory / "image-packages.txt"
    constraints.write_text("".join(f"{package}=={pin}\n" for package, pin in _IMAGE_PACKAGES.items()),
                           encoding="utf-8")
    subprocess.run([
        python, "-m", "pip", "--isolated", "install", "--disable-pip-version-check", "--no-input",
        "--no-cache-dir", "--timeout", "30", "--retries", "2", "--constraint", str(constraints),
        "-r", _REQUIREMENTS[0], "-r", _REQUIREMENTS[1], "runpod==1.10.0", "filelock==3.25.2",
    ], cwd=source, check=True, timeout=540)
    subprocess.run([python, "-c", _BOOTSTRAP_CHECK], cwd=source, check=True, timeout=60)


def main() -> None:
    import fcntl

    commit, source_hash, release = sys.argv[1:4]
    volume = Path(os.environ.get("RUNPOD_VOLUME_PATH", "/runpod-volume"))
    if not volume.is_mount():
        raise RuntimeError("Attach the audiobook worker Network Volume at /runpod-volume.")
    cache = volume / ".audiobook-worker-cache"
    cache.mkdir(mode=0o700, exist_ok=True)
    directory = cache / release
    ready = directory / ".ready"
    with (cache / f"{release}.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not ready.is_file():
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(mode=0o700)
            print("Preparing the audiobook worker on the Network Volume.")
            # A venv's installed scripts embed its absolute path. Build in place under the lock.
            _native_audio(directory, prepare=True)
            _install(directory, commit, source_hash)
            ready.touch(exist_ok=False)

    _native_audio(directory)
    os.chdir(directory / "source")
    python = str(directory / "venv" / "bin" / "python")
    print("Starting the audiobook worker.")
    os.execv(python, [python, "-u", "-m", "tts_audiobook_tool.runpod_worker"])


if __name__ == "__main__":
    main()
