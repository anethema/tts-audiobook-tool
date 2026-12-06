import os
import sys
import threading
import unittest
from contextvars import ContextVar
from unittest.mock import Mock, call, patch

from tts_audiobook_tool import assembly_resources as resources


class AssemblyCpuCountTests(unittest.TestCase):
    def test_v2_quota_is_limited_by_parent_cgroup(self):
        files = {
            "/proc/self/cgroup": "0::/app.slice/job.scope\n",
            "/proc/self/mountinfo": r"52 23 0:34 / /sys/fs/group\040mount rw - cgroup2 cgroup rw",
            "/sys/fs/group mount/app.slice/job.scope/cpu.max": "max 100000",
            "/sys/fs/group mount/app.slice/cpu.max": "250000 100000",
        }
        with patch.object(resources, "_read_text", lambda path: files.get(str(path), "")):
            self.assertEqual(resources._linux_cpu_limit(), 2)

    def test_v1_quota_uses_mount_root_and_counts_fractional_cpu(self):
        files = {
            "/proc/self/cgroup": "4:memory:/user/app\n3:cpu,cpuacct:/user/app\n",
            "/proc/self/mountinfo": "52 23 0:34 /user /sys/fs/cpu rw - cgroup cgroup rw,cpu,cpuacct",
            "/sys/fs/cpu/cpu.cfs_quota_us": "-1",
            "/sys/fs/cpu/app/cpu.cfs_quota_us": "90000",
            "/sys/fs/cpu/app/cpu.cfs_period_us": "100000",
        }
        with patch.object(resources, "_read_text", lambda path: files.get(str(path), "")):
            self.assertEqual(resources._linux_cpu_limit(), 1)

    def test_linux_uses_smaller_of_affinity_and_quota(self):
        with (
            patch.object(sys, "platform", "linux"),
            patch.object(os, "cpu_count", return_value=16),
            patch.object(os, "process_cpu_count", return_value=10, create=True),
            patch.object(os, "sched_getaffinity", return_value={0, 4, 7}, create=True),
            patch.object(resources, "_linux_cpu_limit", side_effect=(None, 2)),
        ):
            self.assertEqual(resources.assembly_cpu_count(), 3)
            self.assertEqual(resources.assembly_cpu_count(), 2)

    def test_windows_uses_affinity_and_falls_back_to_process_count(self):
        with (
            patch.object(sys, "platform", "win32"),
            patch.object(os, "cpu_count", return_value=16),
            patch.object(os, "process_cpu_count", return_value=8, create=True),
            patch.object(resources, "_windows_affinity_count", side_effect=(2, OSError())),
        ):
            self.assertEqual(resources.assembly_cpu_count(), 2)
            self.assertEqual(resources.assembly_cpu_count(), 8)

    def test_missing_cpu_information_defaults_to_one(self):
        with (
            patch.object(sys, "platform", "linux"),
            patch.object(os, "cpu_count", return_value=None),
            patch.object(os, "process_cpu_count", return_value=None, create=True),
            patch.object(os, "sched_getaffinity", side_effect=PermissionError, create=True),
            patch.object(resources, "_read_text", return_value=""),
        ):
            self.assertEqual(resources.assembly_cpu_count(), 1)


class AssemblyPriorityTests(unittest.TestCase):
    def test_linux_changes_only_the_dedicated_native_thread(self):
        caller = threading.get_native_id()
        marker = ContextVar("assembly_test_marker")
        marker.set("export")

        def assemble():
            return resources.run_background_assembly(threading.get_native_id), marker.get()

        with (
            patch.object(sys, "platform", "linux"),
            patch.object(os, "PRIO_PROCESS", 0, create=True),
            patch.object(os, "getpriority", return_value=0, create=True) as getpriority,
            patch.object(os, "setpriority", create=True) as setpriority,
        ):
            worker, value = resources.run_background_assembly(assemble)
        self.assertNotEqual(worker, caller)
        self.assertEqual(value, "export")
        getpriority.assert_called_once_with(0, worker)
        setpriority.assert_called_once_with(0, worker, 5)

    def test_os_priority_failure_still_runs_assembly(self):
        with (
            patch.object(sys, "platform", "linux"),
            patch.object(os, "PRIO_PROCESS", 0, create=True),
            patch.object(os, "getpriority", return_value=0, create=True),
            patch.object(os, "setpriority", side_effect=PermissionError, create=True),
        ):
            self.assertEqual(resources.run_background_assembly(pow, 2, 5), 32)

    def test_windows_restores_priority_and_propagates_export_error(self):
        kernel = Mock()
        kernel.GetCurrentThread.return_value = 12
        kernel.GetThreadPriority.return_value = 0
        kernel.SetThreadPriority.return_value = 1
        error = ValueError("export failure")
        with (
            patch.object(sys, "platform", "win32"),
            patch.object(resources.ctypes, "WinDLL", return_value=kernel, create=True),
            self.assertRaises(ValueError) as raised,
        ):
            resources.run_background_assembly(Mock(side_effect=error))
        self.assertIs(raised.exception, error)
        self.assertEqual(kernel.SetThreadPriority.call_args_list, [call(12, -1), call(12, 0)])

    def test_macos_uses_utility_qos_on_dedicated_thread(self):
        caller = threading.get_native_id()
        libsystem = Mock()
        libsystem.qos_class_self.return_value = 0x15
        qos_threads = []
        libsystem.pthread_set_qos_class_self_np.side_effect = lambda *_: qos_threads.append(threading.get_native_id())
        with (
            patch.object(sys, "platform", "darwin"),
            patch.object(resources.ctypes, "CDLL", return_value=libsystem),
        ):
            worker = resources.run_background_assembly(threading.get_native_id)
        self.assertNotEqual(worker, caller)
        self.assertEqual(qos_threads, [worker])
        libsystem.pthread_set_qos_class_self_np.assert_called_once_with(0x11, 0)
