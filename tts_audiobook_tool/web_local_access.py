"""Request boundary for the loopback-only browser interface."""

from contextlib import suppress
import os
from pathlib import Path
import re
import stat
from time import time
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from tts_audiobook_tool.constants import APP_NAME


_LOOPBACK_HOST = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", re.IGNORECASE)
_FILE_ROUTE_PREFIXES = ("/gradio_api/file=", "/gradio_api/file/")
_CACHE_ENTRY = re.compile(r"[0-9a-f]{64}")
_CACHE_MAX_AGE = 86_400


def _private_dir(path: Path) -> Path:
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError("The browser cache must be a private local directory.")
    if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise OSError("The browser cache must be a private directory owned by the current user.")
    return path


def browser_cache_for_port(port: int) -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        cache_home = Path(os.environ.get("XDG_CACHE_HOME", ""))
        base = cache_home if cache_home.is_absolute() else Path.home() / ".cache"
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    root = _private_dir(base / (APP_NAME + "-browser-cache"))
    return _private_dir(root / str(port)).resolve()


def prune_browser_cache(cache: Path) -> None:
    """Expire old Gradio cache files before the port starts serving requests."""
    cutoff = time() - _CACHE_MAX_AGE
    for folder in cache.iterdir():
        if not _CACHE_ENTRY.fullmatch(folder.name):
            continue
        with suppress(OSError):
            info = folder.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                continue
            for path in folder.iterdir():
                with suppress(OSError):
                    entry = path.lstat()
                    if stat.S_ISREG(entry.st_mode) and entry.st_ctime < cutoff:
                        path.unlink()
            folder.rmdir()


class LocalWebAccess:
    def __init__(self, app: ASGIApp, cache: Path):
        self.app = app
        self.cache = cache.resolve()

    def _cache_file(self, value: str) -> bool:
        try:
            path = Path(value)
            # Reject network paths before resolving. On Windows, opening a UNC
            # path can connect to a remote share even if the request is denied.
            if not path.is_absolute() or value.startswith(("//", "\\")) or ".." in path.parts:
                return False
            if not path.is_relative_to(self.cache) or any(":" in part for part in path.parts[1:]):
                return False
            return path.resolve(strict=True).is_relative_to(self.cache)
        except (OSError, RuntimeError, ValueError):
            return False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        hosts = headers.getlist("host")
        host = hosts[0].lower() if len(hosts) == 1 else ""
        origins = headers.getlist("origin")
        if (
            not _LOOPBACK_HOST.fullmatch(host)
            or any(name == "forwarded" or name.startswith("x-forwarded-") for name in headers.keys())
            or (origins and origins != [f"http://{host}"])
            or (not self._home_navigation(scope, headers) and (
                any(site not in {"none", "same-origin"} for site in headers.getlist("sec-fetch-site"))
                or not self._same_referer(headers, host)
            ))
        ):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await PlainTextResponse("This app only accepts same-origin requests on loopback.", status_code=403)(
                    scope, receive, send,
                )
            return

        if scope["type"] == "http":
            path = scope["path"]
            for prefix in _FILE_ROUTE_PREFIXES:
                if path.startswith(prefix) and not self._cache_file(path[len(prefix):]):
                    await PlainTextResponse("File unavailable.", status_code=404)(scope, receive, send)
                    return

        async def secure_response(message: Message) -> None:
            if message["type"] == "http.response.start":
                response_headers = MutableHeaders(scope=message)
                response_headers.append("Content-Security-Policy", "frame-ancestors 'none'")
                response_headers["Referrer-Policy"] = "same-origin"
                response_headers["X-Content-Type-Options"] = "nosniff"
            await send(message)

        await self.app(scope, receive, secure_response)

    @staticmethod
    def _home_navigation(scope: Scope, headers: Headers) -> bool:
        # A user may open the home page from an external link. Restrict this
        # exception to a top-level navigation with no callback or file target.
        return (
            scope["type"] == "http" and scope["method"] in {"GET", "HEAD"}
            and scope["path"] == "/" and not scope["query_string"]
            and headers.getlist("sec-fetch-mode") == ["navigate"]
            and headers.getlist("sec-fetch-dest") == ["document"]
            and headers.getlist("sec-fetch-user") == ["?1"]
        )

    @staticmethod
    def _same_referer(headers: Headers, host: str) -> bool:
        referers = headers.getlist("referer")
        if not referers:
            return True
        if len(referers) != 1:
            return False
        try:
            referer = urlsplit(referers[0])
        except ValueError:
            return False
        return referer.scheme == "http" and referer.netloc.lower() == host
