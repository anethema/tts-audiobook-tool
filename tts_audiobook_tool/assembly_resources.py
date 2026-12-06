"""CPU limits and scheduler priority for audiobook assembly."""

import ctypes
import os
import re
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from contextvars import copy_context
from ctypes import wintypes
from pathlib import Path, PurePosixPath
from typing import ParamSpec, TypeVar

_Args = ParamSpec("_Args")
_Result = TypeVar("_Result")
_assembly_thread = threading.local()
_ASSEMBLY_NICE = 5
_THREAD_PRIORITY_BELOW_NORMAL = -1
_THREAD_PRIORITY_ERROR_RETURN = 0x7FFFFFFF
_QOS_CLASS_UTILITY = 0x11


def _read_text(path: PurePosixPath) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _mount_path(raw_path: str) -> PurePosixPath:
    return PurePosixPath(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), raw_path))


def _quota_cpu_count(quota: str, period: str) -> int | None:
    try:
        quota_us, period_us = int(quota), int(period)
    except ValueError:
        return None
    if quota_us > 0 and period_us > 0:
        return max(1, quota_us // period_us)
    return None


def _cgroup_cpu_count(directory: PurePosixPath, version: int) -> int | None:
    if version == 2:
        fields = _read_text(directory / "cpu.max").split()
        return _quota_cpu_count(*fields) if len(fields) == 2 else None
    return _quota_cpu_count(
        _read_text(directory / "cpu.cfs_quota_us"),
        _read_text(directory / "cpu.cfs_period_us"),
    )


def _linux_cpu_limit() -> int | None:
    proc = PurePosixPath("/proc/self")
    groups: dict[int, PurePosixPath] = {}
    for line in _read_text(proc / "cgroup").splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, path = fields
        group = PurePosixPath(path)
        if not group.is_absolute() or ".." in group.parts:
            continue
        if hierarchy == "0" and not controllers:
            groups[2] = group
        elif "cpu" in controllers.split(","):
            groups[1] = group

    limits = []
    for line in _read_text(proc / "mountinfo").splitlines():
        mount, _, filesystem = line.partition(" - ")
        mount_fields, filesystem_fields = mount.split(), filesystem.split()
        if len(mount_fields) < 5 or len(filesystem_fields) < 3:
            continue
        filesystem_type, _, options = filesystem_fields[:3]
        if filesystem_type == "cgroup2":
            version = 2
        elif filesystem_type == "cgroup" and "cpu" in options.split(","):
            version = 1
        else:
            continue
        group = groups.get(version)
        if group is None:
            continue
        root, mountpoint = map(_mount_path, mount_fields[3:5])
        if group.is_relative_to(root):
            directory = mountpoint / group.relative_to(root)
        elif group == PurePosixPath("/"):
            # A cgroup namespace can expose its own subtree as the process root.
            directory = mountpoint
        else:
            continue
        while True:
            limit = _cgroup_cpu_count(directory, version)
            if limit is not None:
                limits.append(limit)
            if directory == mountpoint:
                break
            directory = directory.parent
    return min(limits, default=None)


def _windows_affinity_count() -> int:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_current_process = kernel32.GetCurrentProcess
    get_current_process.restype = wintypes.HANDLE
    get_process_affinity = kernel32.GetProcessAffinityMask
    get_process_affinity.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
    )
    get_process_affinity.restype = wintypes.BOOL
    process_mask = ctypes.c_size_t()
    system_mask = ctypes.c_size_t()
    if get_process_affinity(get_current_process(), ctypes.byref(process_mask), ctypes.byref(system_mask)):
        return process_mask.value.bit_count()
    return 0


def assembly_cpu_count() -> int:
    """Return a conservative logical CPU count under the process affinity and CPU quota."""
    count = os.cpu_count() or 1
    with suppress(AttributeError, OSError):
        count = getattr(os, "process_cpu_count", os.cpu_count)() or count
    if sys.platform == "win32":
        with suppress(AttributeError, OSError):
            count = min(count, _windows_affinity_count() or count)
    elif sys.platform == "linux":
        with suppress(AttributeError, OSError):
            count = min(count, len(os.sched_getaffinity(0)) or count)
        quota = _linux_cpu_limit()
        if quota is not None:
            count = min(count, quota)
    return max(1, count)


def _lower_windows_thread_priority() -> Callable[[], None] | None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_current_thread = kernel32.GetCurrentThread
    get_current_thread.restype = wintypes.HANDLE
    get_priority = kernel32.GetThreadPriority
    get_priority.argtypes = (wintypes.HANDLE,)
    get_priority.restype = ctypes.c_int
    set_priority = kernel32.SetThreadPriority
    set_priority.argtypes = (wintypes.HANDLE, ctypes.c_int)
    set_priority.restype = wintypes.BOOL
    thread = get_current_thread()
    previous = get_priority(thread)
    if not _THREAD_PRIORITY_BELOW_NORMAL < previous < _THREAD_PRIORITY_ERROR_RETURN:
        return None
    if not set_priority(thread, _THREAD_PRIORITY_BELOW_NORMAL):
        return None

    def restore() -> None:
        set_priority(thread, previous)

    return restore


def _lower_macos_thread_priority() -> None:
    libsystem = ctypes.CDLL(None)
    qos_class_self = libsystem.qos_class_self
    qos_class_self.argtypes = ()
    qos_class_self.restype = ctypes.c_uint
    set_qos = libsystem.pthread_set_qos_class_self_np
    set_qos.argtypes = (ctypes.c_uint, ctypes.c_int)
    set_qos.restype = ctypes.c_int
    current_qos = qos_class_self()
    if not current_qos or current_qos > _QOS_CLASS_UTILITY:
        set_qos(_QOS_CLASS_UTILITY, 0)


def _lower_current_thread_priority() -> Callable[[], None] | None:
    with suppress(AttributeError, OSError):
        if sys.platform == "win32":
            return _lower_windows_thread_priority()
        if sys.platform == "linux":
            tid = threading.get_native_id()
            if os.getpriority(os.PRIO_PROCESS, tid) < _ASSEMBLY_NICE:
                os.setpriority(os.PRIO_PROCESS, tid, _ASSEMBLY_NICE)
        elif sys.platform == "darwin":
            _lower_macos_thread_priority()
    return None


def initialize_assembly_worker() -> None:
    """Lower the current thread's priority for its lifetime as a dedicated assembly worker."""
    _lower_current_thread_priority()
    _assembly_thread.active = True


@contextmanager
def background_assembly_priority() -> Iterator[None]:
    """Lower current-thread priority. On Unix use only on a disposable assembly thread."""
    if getattr(_assembly_thread, "active", False):
        yield
        return
    restore = _lower_current_thread_priority()
    _assembly_thread.active = True
    try:
        yield
    finally:
        _assembly_thread.active = False
        if restore is not None:
            restore()


def run_background_assembly(
    function: Callable[_Args, _Result], /, *args: _Args.args, **kwargs: _Args.kwargs,
) -> _Result:
    """Run assembly synchronously at lower CPU priority without changing the caller's priority afterward."""
    if sys.platform not in ("linux", "darwin") or getattr(_assembly_thread, "active", False):
        with background_assembly_priority():
            return function(*args, **kwargs)

    # Linux requires privileges to restore nice, and an explicit macOS QoS
    # setting changes priority inference. Keep both scoped to a dedicated thread.
    context = copy_context()
    with ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="audiobook-assembly", initializer=initialize_assembly_worker,
    ) as executor:
        return executor.submit(context.run, function, *args, **kwargs).result()
