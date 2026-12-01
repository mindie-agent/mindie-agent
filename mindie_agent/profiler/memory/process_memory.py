# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Read the operating system's process memory accounting.
[Invariants] Peak RSS is an OS high-water mark, never current RSS mislabeled peak.
  Platform-specific units are decoded without restricting execution placement.
[Timeouts & Locks] Local process counters only; no locks or subprocesses.
[Side-Effect Policy] Read-only. No device or model initialization.
"""
from __future__ import annotations

import sys


def peak_rss_bytes() -> int:
    if sys.platform == "linux":
        # exec retains signal->maxrss from the parent address space. VmHWM
        # belongs to this executable's mm and measures the worker itself.
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        raise RuntimeError("the kernel did not report this process's peak RSS")
    if sys.platform == "win32":
        return _windows_peak_rss_bytes()
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # getrusage specifies bytes on macOS and KiB on other supported Unix hosts.
    return int(value if sys.platform == "darwin" else value * 1024)


def _windows_peak_rss_bytes() -> int:
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel = ctypes.windll.kernel32
    get_current = kernel.GetCurrentProcess
    get_memory_info = getattr(kernel, "K32GetProcessMemoryInfo", None)
    if get_memory_info is None:
        get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_current.restype = wintypes.HANDLE
    get_memory_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD)
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not get_memory_info(get_current(), ctypes.byref(counters), counters.cb):
        raise RuntimeError("Windows could not report this process's peak RSS")
    return counters.PeakWorkingSetSize
