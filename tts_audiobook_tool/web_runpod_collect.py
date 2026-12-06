"""Verify and publish native sound segments returned by a Runpod worker."""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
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
from tts_audiobook_tool.web_runpod_s3 import MAX_ARTIFACT_BYTES, check_collection_cancelled, valid_artifact_name


_SHARD_BYTES = 2 * 1024**3


def _invalid():
    return RunpodError("The Runpod worker returned incomplete or mismatched audio artifacts.")


def _entries(indexed_files, indices, missing):
    entries = []
    names = set()
    for index, item in indexed_files:
        name, size, digest = item.get("name"), item.get("size"), item.get("sha256")
        if (type(index) is not int or index not in indices or index in missing or
                not valid_artifact_name(name) or name.casefold() in names or
                type(size) is not int or not 0 < size <= MAX_ARTIFACT_BYTES or
                not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
            raise _invalid()
        names.add(name.casefold())
        entries.append((index, name, size, digest))
    if sum(size for _, _, size, _ in entries) > _SHARD_BYTES:
        raise _invalid()
    return entries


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
    if (not isinstance(files, list) or len(files) > 2 * len(indices) or
            any(not isinstance(item, dict) for item in files)):
        raise _invalid()
    default_index = indices[0] if len(indices) == 1 else None
    return _entries(((item.get("index", default_index), item) for item in files), indices, missing), missing


def _storage_files(storage, token, indices, folder, cancel_event):
    raw_manifest = storage.read_manifest(token, cancel_event=cancel_event)
    if raw_manifest is None:
        return None
    try:
        manifest = json.loads(raw_manifest)
    except (ValueError, RecursionError):
        raise _invalid() from None
    if not isinstance(manifest, dict) or not manifest.keys() <= {str(index) for index in indices}:
        raise _invalid()
    indexed_files = []
    missing = []
    for index in indices:
        key = str(index)
        if key not in manifest:
            missing.append(index)
            continue
        files = manifest[key]
        if (not isinstance(files, list) or not 1 <= len(files) <= 2 or
                any(not isinstance(item, dict) for item in files)):
            raise _invalid()
        indexed_files.extend((index, item) for item in files)
    entries = _entries(indexed_files, indices, missing)
    storage.download_artifacts(token, entries, folder, cancel_event=cancel_event)
    return entries, missing


def _worker_files(client, token, indices, folder, cancel_event):
    offset = 0
    entries = missing = None
    with tempfile.TemporaryFile(dir=folder) as stream:
        while True:
            check_collection_cancelled(cancel_event)
            page = client.invoke(
                {"version": 1, "action": "collect", "token": token, "indices": indices, "offset": offset},
                cancel_event=cancel_event,
            )
            new_entries, new_missing = _metadata(page, token, indices)
            if len(indices) == 1 and new_missing:
                return [], new_missing
            if entries is None:
                entries, missing = new_entries, new_missing
                total = sum(size for _, _, size, _ in entries)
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
        for _, name, size, digest in entries:
            check_collection_cancelled(cancel_event)
            data = stream.read(size)
            if hashlib.sha256(data).hexdigest() != digest:
                raise _invalid()
            (folder / name).write_bytes(data)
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


def collect_shard(client, project, token, indices, *, validated, cancel_event=None, storage=None,
                  fallback_if_missing=False):
    """Publish each pair with audio last. Retried collection uses the same names."""
    if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{32}", token):
        raise _invalid()
    work = Path(project.dir_path).resolve()
    segments = safe_child(work, Path(project.sound_segments_path).name)
    with tempfile.TemporaryDirectory(dir=work, prefix=".runpod-collect-") as temporary:
        folder = Path(temporary)
        files = None
        if storage is not None:
            files = _storage_files(storage, token, indices, folder, cancel_event)
            # A terminal unsuccessful worker may leave takes but stop before writing its manifest.
            if files is None and not fallback_if_missing:
                raise RunpodError("The Runpod artifact manifest is missing. Check the configured S3 volume.")
        if files is None:
            files = _worker_files(client, token, indices, folder, cancel_event)
        entries, missing = files
        by_line = {}
        for index, name, _, _ in entries:
            by_line.setdefault(index, []).append(folder / name)

        if set(by_line) != set(indices) - set(missing):
            raise _invalid()
        ready = []
        for index, paths in by_line.items():
            check_collection_cancelled(cancel_event)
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

        check_collection_cancelled(cancel_event)
        if ready:
            safe_child(work, "audiobook.abr.m4b").unlink(missing_ok=True)
        for audio, sidecar in ready:
            destination = safe_child(segments, f"{audio.stem} [take {token[:12]}]{audio.suffix}")
            if sidecar:
                sidecar.replace(safe_child(segments, get_segment_stt_info_path(destination).name))
            audio.replace(destination)
            project.sound_segments.record_published_segment(destination, prune=False)
        return set(by_line)
