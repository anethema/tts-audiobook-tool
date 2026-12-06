"""Verify and publish native sound segments returned by a Runpod worker."""
from __future__ import annotations

import base64
import binascii
import hashlib
from pathlib import Path
import re
import tempfile

from tts_audiobook_tool.project_support.segment_transcript_util import SegmentTranscriptUtil
from tts_audiobook_tool.project_support.sound_segment_util import (
    SOUND_SEGMENT_SUFFIXES, SoundSegmentUtil, get_segment_stt_info_path,
)
from tts_audiobook_tool.sound.checkpoint_audio import has_complete_audio
from tts_audiobook_tool.web_runpod_client import RunpodError
from tts_audiobook_tool.web_runpod_manifest import safe_child


def _invalid():
    return RunpodError("The Runpod worker returned incomplete or mismatched audio artifacts.")


def _metadata(page, token, indices):
    if page.get("token") != token:
        raise _invalid()
    if len(indices) == 1:
        if type(page.get("index")) is not int or page["index"] != indices[0]:
            raise _invalid()
        if page.get("missing") is True:
            return [], indices
        missing = []
    else:
        if page.get("indices") != indices:
            raise _invalid()
        missing = page.get("missing")
        if not isinstance(missing, list) or any(type(i) is not int or i not in indices for i in missing):
            raise _invalid()
    files = page.get("files")
    if not isinstance(files, list) or len(files) > 2 * len(indices):
        raise _invalid()
    entries = []
    names = set()
    for item in files:
        if not isinstance(item, dict):
            raise _invalid()
        index = item.get("index", indices[0] if len(indices) == 1 else None)
        name, size, digest = item.get("name"), item.get("size"), item.get("sha256")
        if (type(index) is not int or index not in indices or index in missing or
                not isinstance(name, str) or not name or len(name) > 240 or
                any(ord(c) < 32 or c in '/\\:"<>|?*' for c in name) or
                name != name.rstrip(". ") or name.casefold() in names or
                type(size) is not int or not 0 < size <= 128 * 1024**2 or
                not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
            raise _invalid()
        names.add(name.casefold())
        entries.append((index, name, size, digest))
    return entries, missing


def _check_sidecar(project, index, sidecar):
    try:
        info = SegmentTranscriptUtil.load(sidecar)
    except (TypeError, ValueError, KeyError, OverflowError):
        return False
    return (
        not isinstance(info, str)
        and info.index_1b == index + 1
        and info.language_code == project.language_code
        and info.source == project.phrase_groups[index].spoken_text(project.language_code)
    )


def complete_line(project, index, *, validated):
    for take in project.sound_segments.get_items_for(index):
        path = Path(project.sound_segments_path) / take.file_name
        if not path.is_symlink() and has_complete_audio(path):
            if not validated or _check_sidecar(project, index, get_segment_stt_info_path(path)):
                return True
    return False


def collect_shard(client, project, token, indices, *, validated, cancel_event=None):
    """Publish each pair with audio last. Retried collection uses the same names."""
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        raise _invalid()
    work = Path(project.dir_path).resolve()
    segments = safe_child(work, Path(project.sound_segments_path).name)
    with tempfile.TemporaryDirectory(dir=work, prefix=".runpod-collect-") as temporary:
        folder = Path(temporary)
        offset = 0
        entries = missing = None
        with tempfile.TemporaryFile(dir=folder) as stream:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise RunpodError("Runpod collection stopped.")
                page = client.invoke({"version": 1, "action": "collect", "token": token, "indices": indices, "offset": offset})
                new_entries, new_missing = _metadata(page, token, indices)
                if len(indices) == 1 and new_missing:
                    return set()
                if entries is None:
                    entries, missing = new_entries, new_missing
                    total = sum(size for _, _, size, _ in entries)
                    if total > 2 * 1024**3:
                        raise _invalid()
                if (entries != new_entries or missing != new_missing or page.get("offset") != offset or
                        page.get("total_size") != total or not isinstance(page.get("data"), str) or
                        len(page["data"]) > 6 * 1024**2):
                    raise _invalid()
                try:
                    data = base64.b64decode(page["data"], validate=True)
                except (ValueError, binascii.Error):
                    raise _invalid() from None
                if offset + len(data) > total or (offset < total and not data):
                    raise _invalid()
                stream.write(data)
                offset += len(data)
                if offset == total:
                    break
            stream.seek(0)
            by_line = {}
            for index, name, size, digest in entries:
                path = folder / name
                data = stream.read(size)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise _invalid()
                path.write_bytes(data)
                by_line.setdefault(index, []).append(path)

        if set(by_line) != set(indices) - set(missing):
            raise _invalid()
        ready = []
        for index, paths in by_line.items():
            sounds = [p for p in paths if p.suffix.lower() in SOUND_SEGMENT_SUFFIXES]
            if len(sounds) != 1:
                raise _invalid()
            audio = sounds[0]
            take = SoundSegmentUtil.make_from_file_name(audio.name)
            if (take is None or take.idx != index or take.model != project.get_tts_model_type().value.file_tag or
                    not SoundSegmentUtil.is_current_segment(take, project) or not has_complete_audio(audio)):
                raise _invalid()
            sidecar = get_segment_stt_info_path(audio)
            has_sidecar = sidecar in paths
            if len(paths) != 1 + int(has_sidecar) or (validated and not has_sidecar):
                raise _invalid()
            if has_sidecar and not _check_sidecar(project, index, sidecar):
                raise _invalid()
            ready.append((audio, sidecar if has_sidecar else None))

        if ready:
            safe_child(work, "audiobook.abr.m4b").unlink(missing_ok=True)
        for audio, sidecar in ready:
            destination = safe_child(segments, f"{audio.stem} [take {token[:12]}]{audio.suffix}")
            if sidecar:
                sidecar.replace(safe_child(segments, get_segment_stt_info_path(destination).name))
            audio.replace(destination)
            project.sound_segments.record_published_segment(destination, prune=False)
        return set(by_line)
