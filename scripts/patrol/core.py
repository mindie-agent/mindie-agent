# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Core types, BLOCKER-02 physical oracle contracts, 4-wave scheduler, and runtime primitives for MindIE-Agent live patrol.

[Invariants]
- Zero empty-shell oracles (BLOCKER-02): `CaseSpec` rejects missing/non-callable `oracle_fn`;
  `OracleVerdict` rejects vacuous passes (`passed=True` with empty `checks_passed`) and
  contradictory passes (`passed=True` with non-empty `checks_failed`).
- 4-wave bucketed scheduling (`PatrolScheduler`) strictly enforces `WAVE_ORDER`:
  `parallel-safe` -> `npu-leased` -> `destructive-isolated` -> `host-exclusive`, with a
  default per-Ascend-host SSH cap in `1..3` and RAM circuit-breaker backpressure.
- Non-temp QA sandbox helper (`non_temp_qa_root`) guarantees paths under `.cache/mindie-qa-runs/`
  and rejects `/tmp`, `/private/tmp`, `/var/folders/.../T/`, `tempfile.gettempdir()`, and `\\Temp\\`.
- Every child subprocess enforces Windows `CREATE_NO_WINDOW`; zero raw signal-0 process probes;
  every `except OSError:` is preceded by `except TimeoutError: raise`.
- `sanitize_text` / `_snippet` redact PEM keys, IPv4 addresses, and secret assignments BEFORE slicing.
[Timeouts & Locks] Bounded subprocess/RPC timeouts; global/per-driver/per-host-SSH semaphores,
per-Ascend-host NPU locks, and `RamCircuitBreaker` acquired in strict deadlock-free hierarchy.
[Side-Effect Policy] Pure library module; filesystem or process side effects occur only when callers
explicitly invoke wheel/venv/corpora/machines builders, `_run_cmd`, or `McpStdioClient`.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import ctypes
import json
import os
import re
import select
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows
    _resource = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Types & Canonical Constants
# ---------------------------------------------------------------------------

HostId = Literal["codex", "dsh", "cc", "oc", "kimi", "omp", "agy", "wb"]
GroupId = HostId
AdapterFamily = Literal["codex", "canonical", "claude_wb", "agy", "kimi"]
AutomationLayer = Literal["L1", "L2", "L3"]
TierId = Literal["minimal", "system", "chaos"]
SuiteId = Literal["minimal", "system", "chaos", "all"]
OsTag = Literal["macos", "wsl2", "win11", "linux"]
ConcurrencyClass = Literal[
    "parallel-safe",
    "host-exclusive",
    "npu-leased",
    "destructive-isolated",
]
CaseStatus = Literal["PASS", "FAIL", "PARTIAL", "SKIPPED", "DRY_RUN"]

SCHEMA_VERSION: str = "mindie-live-patrol/2"

ALL_HOST_IDS: tuple[HostId, ...] = ("codex", "dsh", "cc", "oc", "kimi", "omp", "agy", "wb")
HEADLESS_HOST_IDS: tuple[HostId, ...] = ("codex", "dsh", "cc", "oc", "kimi", "omp")
GUI_HOST_IDS: tuple[HostId, ...] = ("agy", "wb")
DEFAULT_GROUPS: tuple[HostId, ...] = ("codex", "dsh")

VALID_GROUPS: frozenset[str] = frozenset(ALL_HOST_IDS)
VALID_SUITES: frozenset[str] = frozenset({"minimal", "system", "chaos", "all"})
_VALID_TIERS: frozenset[str] = frozenset({"minimal", "system", "chaos"})
_VALID_OS_TAGS: frozenset[str] = frozenset({"macos", "wsl2", "win11", "linux"})
_VALID_AUTOMATION_LAYERS: frozenset[str] = frozenset({"L1", "L2", "L3"})
_VALID_SEVERITIES: frozenset[str] = frozenset({"P0", "P1", "P2"})

CORPORA_BUNDLE_ENTRIES: tuple[str, ...] = ("corpus-manifest.json", "nodes", "vocab", "evidence")
FORBIDDEN_SHARED_QUEUE_DIRS: frozenset[str] = frozenset(
    {"/tmp/mindie-hostqueue", "/var/tmp/mindie-coord/v2"}
)
DESTRUCTIVE_COMMANDS: tuple[str, ...] = ("npu_reset", "npu-smi set", "shutdown", "reboot", "mkfs")

KNOWN_MCP_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "kb_query",
        "kb_explain",
        "remote_admin",
        # canonical / dsh / opencode / omp
        "remote_read",
        "remote_write",
        "remote_edit",
        "remote_apply_patch",
        "remote_glob",
        "remote_grep",
        "remote_ls",
        "remote_bash",
        "remote_job",
        # codex
        "remote_exec_command",
        "remote_write_stdin",
        # claude_wb / kimi
        "remote_Read",
        "remote_Write",
        "remote_Edit",
        "remote_ApplyPatch",
        "remote_Glob",
        "remote_Grep",
        "remote_Ls",
        "remote_Bash",
        "remote_Task",
        # agy
        "remote_read_file",
        "remote_write_file",
        "remote_edit_file",
        "remote_find_by_name",
        "remote_grep_search",
        "remote_list_dir",
        "remote_run_command",
        "remote_manage_task",
    }
)

_HOST_HOME_ENV_KEYS: tuple[str, ...] = (
    "CODEX_HOME",
    "CLAUDE_CONFIG_DIR",
    "AGY_CONFIG_DIR",
    "DSH_HOME",
    "DSH_CONFIG_DIR",
    "KIMI_HOME",
    "KIMI_CODE_HOME",
    "KIMI_SHARE_DIR",
    "WORKBUDDY_HOME",
    "OPENCODE_CONFIG_DIR",
    "OMP_HOME",
    "PI_CODING_AGENT_DIR",
)

_GIB: int = 1024**3
MIN_AVAILABLE_RAM_GIB: float = 1.5
MIN_AVAILABLE_RAM_BYTES: int = int(MIN_AVAILABLE_RAM_GIB * _GIB)
DEFAULT_PER_HOST_SSH_CAP: int = 3
RSS_WATCHDOG_GIB: float = 1.5

WAVE_ORDER: tuple[ConcurrencyClass, ...] = (
    "parallel-safe",
    "npu-leased",
    "destructive-isolated",
    "host-exclusive",
)

_T = TypeVar("_T")

# ---------------------------------------------------------------------------
# Privacy & Redaction Primitives
# ---------------------------------------------------------------------------

_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----.*?-----END [A-Z0-9 ]+PRIVATE KEY-----",
    re.DOTALL,
)
_SECRET_KV_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|password|passwd|secret)\s*([:=])\s*([^\s'\",;}{]+)"
)


def sanitize_text(text: str) -> str:
    """Redact PEM private keys, IPv4 addresses, and credential assignments from logs/reports."""
    cleaned = _PEM_RE.sub("<PRIVATE_KEY_REDACTED>", text)
    cleaned = _IPV4_RE.sub("<IP>", cleaned)
    cleaned = _SECRET_KV_RE.sub(r"\1\2<REDACTED>", cleaned)
    return cleaned


def sanitize_payload(obj: Any) -> Any:
    """Recursively sanitize string leaves in structured report dictionaries/lists/tuples."""
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, Mapping):
        return {k: sanitize_payload(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_payload(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(sanitize_payload(item) for item in obj)
    return obj


def _snippet(text: str, limit: int = 80) -> str:
    """Sanitize full text BEFORE slicing so partial IPv4 addresses or secrets can never leak."""
    return sanitize_text(text).strip()[:limit]


# ---------------------------------------------------------------------------
# Strict Physical Oracle Contracts (BLOCKER-02)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OracleVerdict:
    """Strict physical verification verdict emitted by every case oracle (zero vacuous pass)."""

    passed: bool
    checks_passed: tuple[str, ...]
    checks_failed: tuple[str, ...]
    metrics: Mapping[str, float | int | str] = field(default_factory=dict)
    defect_severity: Literal["P0", "P1", "P2"] | None = None
    suspected_module: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.passed, bool):
            raise TypeError(f"OracleVerdict.passed must be bool, got {type(self.passed).__name__}")
        if isinstance(self.checks_passed, (str, bytes)) or not isinstance(
            self.checks_passed, tuple
        ):
            raise TypeError("OracleVerdict.checks_passed must be a tuple[str, ...]")
        if isinstance(self.checks_failed, (str, bytes)) or not isinstance(
            self.checks_failed, tuple
        ):
            raise TypeError("OracleVerdict.checks_failed must be a tuple[str, ...]")
        if any(not isinstance(c, str) or not c.strip() for c in self.checks_passed):
            raise ValueError("OracleVerdict.checks_passed must contain only non-empty strings")
        if any(not isinstance(c, str) or not c.strip() for c in self.checks_failed):
            raise ValueError("OracleVerdict.checks_failed must contain only non-empty strings")
        if self.passed and self.checks_failed:
            raise ValueError(
                f"OracleVerdict cannot have passed=True with checks_failed={self.checks_failed!r}"
            )
        if self.passed and not self.checks_passed:
            raise ValueError(
                "OracleVerdict cannot have passed=True with empty checks_passed (vacuous pass forbidden)"
            )
        if self.defect_severity is not None and self.defect_severity not in _VALID_SEVERITIES:
            raise ValueError(f"Invalid defect_severity: {self.defect_severity!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks_passed": [sanitize_text(c) for c in self.checks_passed],
            "checks_failed": [sanitize_text(c) for c in self.checks_failed],
            "metrics": {
                str(k): sanitize_text(v) if isinstance(v, str) else v
                for k, v in self.metrics.items()
            },
            "defect_severity": self.defect_severity,
            "suspected_module": self.suspected_module,
        }


def build_oracle_verdict(
    checks: Sequence[tuple[str, bool]],
    *,
    metrics: Mapping[str, float | int | str] | None = None,
    defect_severity: Literal["P0", "P1", "P2"] | None = None,
    suspected_module: str = "",
) -> OracleVerdict:
    """Build an `OracleVerdict` from a non-empty sequence of `(check_name, ok)` tuples."""
    if not checks:
        raise ValueError("build_oracle_verdict requires at least one physical check")
    passed_names: list[str] = []
    failed_names: list[str] = []
    for name, ok in checks:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Check name must be a non-empty string, got {name!r}")
        if bool(ok):
            passed_names.append(name)
        else:
            failed_names.append(name)
    all_ok = len(failed_names) == 0 and len(passed_names) > 0
    return OracleVerdict(
        passed=all_ok,
        checks_passed=tuple(passed_names),
        checks_failed=tuple(failed_names),
        metrics=dict(metrics) if metrics is not None else {},
        defect_severity=None if all_ok else defect_severity,
        suspected_module="" if all_ok else suspected_module,
    )


@dataclass(frozen=True, slots=True)
class CaseSpec:
    """Immutable specification of a single patrol case with mandatory physical oracle."""

    id: str
    tier: TierId
    domain: str
    title: str
    srs_ids: tuple[str, ...]
    os_tags: frozenset[OsTag]
    supported_hosts: frozenset[HostId] | None
    requires_npu: bool
    concurrency_class: ConcurrencyClass
    automation_layer: AutomationLayer
    timeout_s: float
    runner_fn: Callable[..., Any]
    oracle_fn: Callable[..., OracleVerdict]
    cleanup_fn: Callable[..., Any] | None = None

    @property
    def case_id(self) -> str:
        return self.id

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(f"CaseSpec.id must be a non-empty string, got {self.id!r}")
        if self.tier not in _VALID_TIERS:
            raise ValueError(f"CaseSpec.tier must be in {sorted(_VALID_TIERS)}, got {self.tier!r}")
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError(f"CaseSpec.domain must be a non-empty string, got {self.domain!r}")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError(f"CaseSpec.title must be a non-empty string, got {self.title!r}")
        if (
            not self.srs_ids
            or isinstance(self.srs_ids, (str, bytes))
            or not all(isinstance(s, str) and s.strip() for s in self.srs_ids)
        ):
            raise ValueError(f"{self.id}: srs_ids must be a non-empty tuple of non-empty strings")
        if not self.os_tags or not all(tag in _VALID_OS_TAGS for tag in self.os_tags):
            raise ValueError(f"{self.id}: os_tags must be a non-empty subset of {_VALID_OS_TAGS}")
        if self.supported_hosts is not None and (
            not self.supported_hosts or not all(h in VALID_GROUPS for h in self.supported_hosts)
        ):
            raise ValueError(
                f"{self.id}: supported_hosts must be None or a non-empty subset of {sorted(VALID_GROUPS)}"
            )
        if not isinstance(self.requires_npu, bool):
            raise TypeError(f"{self.id}: requires_npu must be bool")
        if self.concurrency_class not in WAVE_ORDER:
            raise ValueError(
                f"{self.id}: concurrency_class must be in {WAVE_ORDER}, got {self.concurrency_class!r}"
            )
        if self.automation_layer not in _VALID_AUTOMATION_LAYERS:
            raise ValueError(
                f"{self.id}: automation_layer must be in {sorted(_VALID_AUTOMATION_LAYERS)}, "
                f"got {self.automation_layer!r}"
            )
        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or self.timeout_s <= 0
        ):
            raise ValueError(f"{self.id}: timeout_s must be > 0, got {self.timeout_s!r}")
        if not callable(self.runner_fn):
            raise TypeError(f"{self.id}: runner_fn must be callable, got {self.runner_fn!r}")
        if not callable(self.oracle_fn):
            raise TypeError(
                f"{self.id}: BLOCKER-02 violation — oracle_fn must be callable, got {self.oracle_fn!r}"
            )
        if self.cleanup_fn is not None and not callable(self.cleanup_fn):
            raise TypeError(f"{self.id}: cleanup_fn must be callable or None")

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "case_id": self.id,
            "tier": self.tier,
            "domain": self.domain,
            "title": self.title,
            "srs_ids": list(self.srs_ids),
            "os_tags": sorted(self.os_tags),
            "supported_hosts": (
                sorted(self.supported_hosts)
                if self.supported_hosts is not None
                else list(ALL_HOST_IDS)
            ),
            "requires_npu": self.requires_npu,
            "concurrency_class": self.concurrency_class,
            "automation_layer": self.automation_layer,
            "timeout_s": self.timeout_s,
        }


class CaseRegistry(Mapping[str, CaseSpec]):
    """Ordered, duplicate-rejecting registry mapping `case_id -> CaseSpec`."""

    def __init__(self, specs: Sequence[CaseSpec] = ()) -> None:
        self._specs: dict[str, CaseSpec] = {}
        if specs:
            self.register_many(specs)

    def register(self, spec: CaseSpec) -> None:
        if not isinstance(spec, CaseSpec):
            raise TypeError(f"CaseRegistry.register expects CaseSpec, got {type(spec).__name__}")
        if spec.id in self._specs:
            raise ValueError(f"Duplicate CaseSpec id registered: {spec.id!r}")
        self._specs[spec.id] = spec

    def register_many(self, specs: Sequence[CaseSpec]) -> None:
        for spec in specs:
            self.register(spec)

    def __getitem__(self, case_id: str) -> CaseSpec:
        return self._specs[case_id]

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)

    def by_tier(self, tier: TierId) -> tuple[CaseSpec, ...]:
        if tier not in _VALID_TIERS:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {sorted(_VALID_TIERS)}")
        return tuple(spec for spec in self._specs.values() if spec.tier == tier)

    def case_ids(self, tier: TierId | None = None) -> tuple[str, ...]:
        if tier is None:
            return tuple(self._specs.keys())
        return tuple(spec.id for spec in self.by_tier(tier))


# ---------------------------------------------------------------------------
# Cross-Platform RAM Probe & Live RAM Circuit-Breaker Concurrency Controller
# ---------------------------------------------------------------------------


class _DarwinVMStatistics64(ctypes.Structure):
    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


class _WinMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def read_host_memory_bytes() -> tuple[int, int]:
    """Return `(total_bytes, available_bytes)` using zero-subprocess OS memory APIs."""
    if sys.platform == "darwin":
        try:
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        except TimeoutError:
            raise
        except OSError:
            return (0, 0)
        lib.mach_host_self.restype = ctypes.c_uint32
        lib.host_page_size.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t)]
        lib.host_page_size.restype = ctypes.c_int
        lib.host_statistics64.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.host_statistics64.restype = ctypes.c_int
        lib.sysctlbyname.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.sysctlbyname.restype = ctypes.c_int
        total_c = ctypes.c_uint64(0)
        total_len = ctypes.c_size_t(ctypes.sizeof(total_c))
        total_bytes = (
            int(total_c.value)
            if lib.sysctlbyname(
                b"hw.memsize", ctypes.byref(total_c), ctypes.byref(total_len), None, 0
            )
            == 0
            else 0
        )
        host = lib.mach_host_self()
        page_size = ctypes.c_size_t(0)
        if lib.host_page_size(host, ctypes.byref(page_size)) != 0 or page_size.value == 0:
            return (total_bytes, 0)
        vm = _DarwinVMStatistics64()
        count = ctypes.c_uint32(
            ctypes.sizeof(_DarwinVMStatistics64) // ctypes.sizeof(ctypes.c_uint32)
        )
        if lib.host_statistics64(host, 4, ctypes.byref(vm), ctypes.byref(count)) != 0:
            return (total_bytes, 0)
        avail_pages = int(vm.free_count) + int(vm.inactive_count) + int(vm.purgeable_count)
        return (total_bytes, avail_pages * int(page_size.value))

    if sys.platform == "win32":
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return (0, 0)
        status = _WinMemoryStatusEx()
        status.dwLength = ctypes.sizeof(_WinMemoryStatusEx)
        if not windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return (0, 0)
        return (int(status.ullTotalPhys), int(status.ullAvailPhys))

    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return (0, 0)
    values_kb: dict[str, int] = {}
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                key = parts[0][:-1]
                if parts[1].isdigit():
                    values_kb[key] = int(parts[1])
    except TimeoutError:
        raise
    except OSError:
        return (0, 0)
    total = values_kb.get("MemTotal", 0) * 1024
    if "MemAvailable" in values_kb:
        avail = values_kb["MemAvailable"] * 1024
    else:
        avail = (
            values_kb.get("MemFree", 0)
            + values_kb.get("Buffers", 0)
            + values_kb.get("Cached", 0)
        ) * 1024
    return (total, avail)


def read_process_rss_bytes() -> int:
    """Return current process RSS in bytes without spawning subprocesses."""
    if sys.platform.startswith("linux"):
        proc_status = Path("/proc/self/status")
        try:
            text = (
                proc_status.read_text(encoding="utf-8", errors="replace")
                if proc_status.is_file()
                else ""
            )
        except TimeoutError:
            raise
        except OSError:
            text = ""
        for line in text.splitlines():
            if not line.startswith("VmRSS:"):
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    if _resource is not None:
        maxrss = int(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss)
        return maxrss if sys.platform == "darwin" else maxrss * 1024
    return 0


@dataclass(frozen=True, slots=True)
class ConcurrencyPlan:
    """Resolved RAM-guarded worker budget for parallel multi-group patrol execution."""

    mode: str
    max_total_workers: int
    per_group_workers: int
    host_total_ram_gib: float
    host_avail_ram_gib: float
    min_avail_ram_gib: float = MIN_AVAILABLE_RAM_GIB

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "max_total_workers": self.max_total_workers,
            "per_group_workers": self.per_group_workers,
            "host_total_ram_gib": round(self.host_total_ram_gib, 2),
            "host_avail_ram_gib": round(self.host_avail_ram_gib, 2),
            "min_avail_ram_gib": self.min_avail_ram_gib,
        }


def resolve_concurrency_plan(
    concurrency_arg: str,
    *,
    group_count: int,
    total_ram_bytes: int | None = None,
    avail_ram_bytes: int | None = None,
) -> ConcurrencyPlan:
    """Compute RAM-guarded concurrency budget (`auto` caps 16 GiB hosts at <=6 total, 3-4/group)."""
    detected_total, detected_avail = read_host_memory_bytes()
    total_b = detected_total if total_ram_bytes is None else total_ram_bytes
    avail_b = detected_avail if avail_ram_bytes is None else avail_ram_bytes
    total_gib = total_b / float(_GIB) if total_b > 0 else 16.0
    avail_gib = avail_b / float(_GIB) if avail_b > 0 else 0.0
    groups_n = max(1, group_count)

    spec = concurrency_arg.strip().lower()
    if spec == "auto":
        if total_gib <= 18.0:
            max_total = 6 if groups_n >= 2 else 4
            per_group = 3 if groups_n >= 2 else 4
        elif total_gib <= 36.0:
            max_total = 10 if groups_n >= 2 else 6
            per_group = 5 if groups_n >= 2 else 6
        else:
            max_total = 16 if groups_n >= 2 else 8
            per_group = 8
        return ConcurrencyPlan(
            mode="auto",
            max_total_workers=max_total,
            per_group_workers=per_group,
            host_total_ram_gib=total_gib,
            host_avail_ram_gib=avail_gib,
        )

    parsed = int(spec)
    if parsed < 1:
        raise ValueError(f"--concurrency must be 'auto' or integer >= 1, got {concurrency_arg!r}")
    per_group = max(1, (parsed + groups_n - 1) // groups_n)
    return ConcurrencyPlan(
        mode=str(parsed),
        max_total_workers=parsed,
        per_group_workers=per_group,
        host_total_ram_gib=total_gib,
        host_avail_ram_gib=avail_gib,
    )


class RamCircuitBreaker:
    """Pauses new live process spawns whenever host available RAM drops below `min_avail_bytes`."""

    def __init__(
        self,
        *,
        max_total_workers: int,
        min_avail_bytes: int = MIN_AVAILABLE_RAM_BYTES,
        poll_interval_s: float = 0.5,
        max_wait_s: float = 90.0,
    ) -> None:
        self._sem = threading.Semaphore(max(1, max_total_workers))
        self._min_avail_bytes = min_avail_bytes
        self._poll_interval_s = poll_interval_s
        self._max_wait_s = max_wait_s
        self._pause_events = 0
        self._lock = threading.Lock()

    @property
    def pause_events(self) -> int:
        with self._lock:
            return self._pause_events

    def _ram_ok(self) -> bool:
        try:
            from mindie_agent.core.platform import check_local_ram_circuit_breaker

            res = check_local_ram_circuit_breaker(min_available_bytes=self._min_avail_bytes)
            if res.total_bytes > 0:
                return bool(res.ok)
        except TimeoutError:
            raise
        except Exception:
            pass
        total_b, avail_b = read_host_memory_bytes()
        if total_b <= 0:
            return True
        return avail_b >= self._min_avail_bytes

    def acquire_slot(self) -> None:
        self._sem.acquire()
        deadline = time.monotonic() + self._max_wait_s
        paused = False
        while not self._ram_ok() and time.monotonic() < deadline:
            if not paused:
                paused = True
                with self._lock:
                    self._pause_events += 1
            time.sleep(self._poll_interval_s)

    def release_slot(self) -> None:
        self._sem.release()

    @contextlib.contextmanager
    def slot(self) -> Iterator[None]:
        self.acquire_slot()
        try:
            yield
        finally:
            self.release_slot()


# ---------------------------------------------------------------------------
# 4-Wave Bucketed PatrolScheduler
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScheduledWave:
    """Single wave bucket containing cases sharing one `concurrency_class`."""

    concurrency_class: ConcurrencyClass
    cases: tuple[CaseSpec, ...]


@dataclass(frozen=True, slots=True)
class ScheduledPlan:
    """Canonical 4-wave execution plan with per-Ascend-host SSH concurrency cap."""

    waves: tuple[ScheduledWave, ...]
    per_host_ssh_cap: int = DEFAULT_PER_HOST_SSH_CAP


@dataclass(frozen=True, slots=True)
class ScheduledTask:
    """Concrete `(host_id, spec, ascend_host)` work unit for multi-host bucketed execution."""

    spec: CaseSpec
    host_id: HostId
    ascend_host: str = ""
    payload: Any = None


class PatrolScheduler:
    """4-wave bucketed scheduler enforcing wave barriers, SSH caps, NPU locks, and RAM guard."""

    DEFAULT_PER_HOST_SSH_CAP: int = DEFAULT_PER_HOST_SSH_CAP

    def __init__(
        self,
        *,
        max_total_workers: int = 4,
        per_driver_workers: int = 2,
        per_host_ssh_cap: int = DEFAULT_PER_HOST_SSH_CAP,
        min_avail_bytes: int = MIN_AVAILABLE_RAM_BYTES,
        rss_watchdog_gib: float = RSS_WATCHDOG_GIB,
    ) -> None:
        if max_total_workers < 1:
            raise ValueError(f"max_total_workers must be >= 1, got {max_total_workers}")
        if per_driver_workers < 1:
            raise ValueError(f"per_driver_workers must be >= 1, got {per_driver_workers}")
        if per_host_ssh_cap < 1:
            raise ValueError(f"per_host_ssh_cap must be >= 1, got {per_host_ssh_cap}")
        if rss_watchdog_gib <= 0:
            raise ValueError(f"rss_watchdog_gib must be > 0, got {rss_watchdog_gib}")
        self.max_total_workers = max_total_workers
        self.per_driver_workers = per_driver_workers
        self.per_host_ssh_cap = per_host_ssh_cap
        self.min_avail_bytes = min_avail_bytes
        self.rss_watchdog_gib = rss_watchdog_gib
        self.global_sem = threading.Semaphore(max_total_workers)
        self.breaker = RamCircuitBreaker(
            max_total_workers=max_total_workers,
            min_avail_bytes=min_avail_bytes,
        )
        self._lock_table_guard = threading.Lock()
        self._driver_sems: dict[str, threading.Semaphore] = {}
        self._ssh_sems: dict[str, threading.Semaphore] = {}
        self._npu_locks: dict[str, threading.Lock] = {}

    def driver_semaphore(self, host_id: str) -> threading.Semaphore:
        with self._lock_table_guard:
            sem = self._driver_sems.get(host_id)
            if sem is None:
                sem = threading.Semaphore(self.per_driver_workers)
                self._driver_sems[host_id] = sem
            return sem

    def remote_ssh_semaphore(self, ascend_host: str) -> threading.Semaphore:
        with self._lock_table_guard:
            sem = self._ssh_sems.get(ascend_host)
            if sem is None:
                sem = threading.Semaphore(self.per_host_ssh_cap)
                self._ssh_sems[ascend_host] = sem
            return sem

    def npu_host_lock(self, ascend_host: str) -> threading.Lock:
        with self._lock_table_guard:
            lock = self._npu_locks.get(ascend_host)
            if lock is None:
                lock = threading.Lock()
                self._npu_locks[ascend_host] = lock
            return lock

    def check_rss_watchdog(self) -> tuple[bool, float]:
        """Return `(within_budget, rss_gib)` against `rss_watchdog_gib`."""
        rss_gib = read_process_rss_bytes() / float(_GIB)
        return (rss_gib <= self.rss_watchdog_gib, rss_gib)

    def schedule_plan(self, specs: Sequence[CaseSpec]) -> ScheduledPlan:
        """Bucket specs strictly in `WAVE_ORDER`, sorted by `spec.id` within each wave."""
        buckets: dict[ConcurrencyClass, list[CaseSpec]] = {cls: [] for cls in WAVE_ORDER}
        for spec in specs:
            if not isinstance(spec, CaseSpec):
                raise TypeError(f"schedule_plan expects CaseSpec items, got {type(spec).__name__}")
            if spec.concurrency_class not in buckets:
                raise ValueError(f"Unsupported concurrency_class: {spec.concurrency_class!r}")
            buckets[spec.concurrency_class].append(spec)
        waves = tuple(
            ScheduledWave(
                concurrency_class=wave_cls,
                cases=tuple(sorted(buckets[wave_cls], key=lambda item: item.id)),
            )
            for wave_cls in WAVE_ORDER
            if buckets[wave_cls]
        )
        return ScheduledPlan(waves=waves, per_host_ssh_cap=self.per_host_ssh_cap)

    def _unpack_item(
        self,
        item: CaseSpec | ScheduledTask,
        *,
        default_host_id: HostId,
        default_ascend_host: str,
    ) -> tuple[CaseSpec, str, str]:
        if isinstance(item, ScheduledTask):
            return item.spec, item.host_id, item.ascend_host or default_ascend_host
        if isinstance(item, CaseSpec):
            return item, default_host_id, default_ascend_host
        raise TypeError(f"Expected CaseSpec or ScheduledTask, got {type(item).__name__}")

    def _run_with_locks(
        self,
        item: Any,
        executor: Callable[[Any], _T],
        *,
        host_id: str,
        ascend_host: str,
        acquire_npu_lock: bool,
        acquire_ssh_sem: bool,
        cleanup_fn: Callable[[Any], Any] | None,
    ) -> _T:
        with contextlib.ExitStack() as stack:
            if acquire_npu_lock:
                stack.enter_context(self.npu_host_lock(ascend_host or "default"))
            stack.enter_context(self.driver_semaphore(host_id))
            if acquire_ssh_sem and ascend_host:
                stack.enter_context(self.remote_ssh_semaphore(ascend_host))
            stack.enter_context(self.global_sem)
            stack.enter_context(self.breaker.slot())
            try:
                return executor(item)
            finally:
                if cleanup_fn is not None:
                    cleanup_fn(item)

    def run_bucketed(
        self,
        items: Sequence[CaseSpec | ScheduledTask],
        executor: Callable[[Any], _T],
        *,
        cleanup_fn: Callable[[Any], Any] | None = None,
        default_host_id: HostId = "codex",
        default_ascend_host: str = "",
    ) -> list[_T]:
        """Execute items across 4 strict waves: parallel-safe -> npu-leased -> destructive-isolated -> host-exclusive."""
        buckets: dict[ConcurrencyClass, list[tuple[CaseSpec, str, str, Any]]] = {
            cls: [] for cls in WAVE_ORDER
        }
        for item in items:
            spec, host_id, ascend_host = self._unpack_item(
                item,
                default_host_id=default_host_id,
                default_ascend_host=default_ascend_host,
            )
            buckets[spec.concurrency_class].append((spec, host_id, ascend_host, item))

        results: list[_T] = []
        for wave_cls in WAVE_ORDER:
            entries = sorted(buckets[wave_cls], key=lambda row: (row[0].id, row[1]))
            if not entries:
                continue

            if wave_cls == "parallel-safe":
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=self.max_total_workers,
                    thread_name_prefix="patrol-wave-a",
                ) as pool:
                    futures = [
                        pool.submit(
                            self._run_with_locks,
                            raw_item,
                            executor,
                            host_id=host_id,
                            ascend_host=ascend_host,
                            acquire_npu_lock=False,
                            acquire_ssh_sem=spec.requires_npu,
                            cleanup_fn=cleanup_fn,
                        )
                        for spec, host_id, ascend_host, raw_item in entries
                    ]
                    results.extend(fut.result() for fut in futures)
            elif wave_cls == "npu-leased":
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=self.max_total_workers,
                    thread_name_prefix="patrol-worker",
                ) as pool:
                    futures = [
                        pool.submit(
                            self._run_with_locks,
                            raw_item,
                            executor,
                            host_id=host_id,
                            ascend_host=ascend_host,
                            acquire_npu_lock=True,
                            acquire_ssh_sem=bool(ascend_host),
                            cleanup_fn=cleanup_fn,
                        )
                        for _spec, host_id, ascend_host, raw_item in entries
                    ]
                    results.extend(fut.result() for fut in futures)
            elif wave_cls == "destructive-isolated":
                for spec, host_id, ascend_host, raw_item in entries:
                    results.append(
                        self._run_with_locks(
                            raw_item,
                            executor,
                            host_id=host_id,
                            ascend_host=ascend_host,
                            acquire_npu_lock=spec.requires_npu,
                            acquire_ssh_sem=spec.requires_npu,
                            cleanup_fn=cleanup_fn,
                        )
                    )
            else:  # host-exclusive (strictly serial max=1)
                for _spec, host_id, ascend_host, raw_item in entries:
                    results.append(
                        self._run_with_locks(
                            raw_item,
                            executor,
                            host_id=host_id,
                            ascend_host=ascend_host,
                            acquire_npu_lock=False,
                            acquire_ssh_sem=False,
                            cleanup_fn=cleanup_fn,
                        )
                    )
        return results


# ---------------------------------------------------------------------------
# Temp-Path Guard & Clean Sandbox Utilities
# ---------------------------------------------------------------------------

_POSIX_TEMP_PREFIXES: tuple[str, ...] = (
    "/tmp",
    "/private/tmp",
    "/var/tmp",
    "/private/var/tmp",
)
_WINDOWS_TEMP_SEG_RE = re.compile(r"(?:^|/)temp(?:/|$)", re.IGNORECASE)
_DARWIN_VAR_FOLDERS_T_RE = re.compile(r"(?:^|/)(?:private/)?var/folders/[^/]+/[^/]+/T(?:/|$)")


def _normalize_slash_path(raw: str) -> str:
    return raw.replace("\\", "/").rstrip("/") or "/"


def is_temp_path(path: Path) -> bool:
    """Return True if `path` (raw or resolved) lives inside any OS temp directory."""
    candidates: list[str] = [
        _normalize_slash_path(str(path)),
        _normalize_slash_path(path.as_posix()),
    ]
    try:
        resolved = path.resolve(strict=False)
        candidates.append(_normalize_slash_path(str(resolved)))
        candidates.append(_normalize_slash_path(resolved.as_posix()))
    except TimeoutError:
        raise
    except OSError:
        pass

    sys_tmp_prefixes: list[str] = []
    raw_tmp = Path(tempfile.gettempdir())
    sys_tmp_prefixes.append(_normalize_slash_path(str(raw_tmp)))
    try:
        sys_tmp_prefixes.append(_normalize_slash_path(str(raw_tmp.resolve(strict=False))))
    except TimeoutError:
        raise
    except OSError:
        pass

    for norm in candidates:
        lower = norm.lower()
        for prefix in _POSIX_TEMP_PREFIXES:
            if norm == prefix or norm.startswith(prefix + "/"):
                return True
        if "/var/folders/" in norm or _DARWIN_VAR_FOLDERS_T_RE.search(norm):
            return True
        if _WINDOWS_TEMP_SEG_RE.search(lower):
            return True
        for tmp_prefix in sys_tmp_prefixes:
            if not tmp_prefix or tmp_prefix == "/":
                continue
            if norm == tmp_prefix or norm.startswith(tmp_prefix + "/"):
                return True
            if sys.platform == "win32":
                low_tmp = tmp_prefix.lower()
                if lower == low_tmp or lower.startswith(low_tmp + "/"):
                    return True
    return False


def non_temp_qa_root(
    run_id: str,
    *,
    home_dir: Path | None = None,
    repo_root: Path | None = None,
) -> Path:
    """Compute `<base>/.cache/mindie-qa-runs/<run_id>` guaranteed outside all temp directories."""
    safe_run_id = re.sub(r"[^A-Za-z0-9._-]", "-", run_id.strip()) or "patrol"
    base = home_dir if home_dir is not None else Path.home()
    fallback_root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    if is_temp_path(base):
        base = fallback_root
    candidate = base / ".cache" / "mindie-qa-runs" / safe_run_id
    if is_temp_path(candidate):
        candidate = fallback_root / ".cache" / "mindie-qa-runs" / safe_run_id
    if is_temp_path(candidate):
        raise ValueError(
            f"Unable to compute non-temp QA root for run_id={run_id!r}; candidate={candidate}"
        )
    return candidate


# ---------------------------------------------------------------------------
# Subprocess, Synthetic Fixtures & Environment Helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _win_creationflags() -> int:
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return 0


def _run_cmd(
    argv: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 60.0,
    input_text: str | None = None,
) -> tuple[int, str, str, float]:
    """Run a child command with Windows no-window safety and explicit timeout."""
    t0 = time.perf_counter()
    kwargs: dict[str, Any] = {
        "cwd": str(cwd) if cwd is not None else None,
        "env": dict(env) if env is not None else None,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout_s,
        "check": False,
        "input": input_text,
    }
    flags = _win_creationflags()
    if flags:
        kwargs["creationflags"] = flags
    try:
        proc = subprocess.run(list(argv), **kwargs)
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = (
            exc.stdout.decode("utf-8", "replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        err = (
            exc.stderr.decode("utf-8", "replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        return 124, out, f"TIMEOUT after {timeout_s}s: {err}", elapsed_ms
    except TimeoutError:
        raise
    except OSError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return 127, "", f"OSError launching {argv[0] if argv else ''}: {exc}", elapsed_ms
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, proc.stdout, proc.stderr, elapsed_ms


def _clean_subprocess_env(
    *,
    config_home: Path,
    data_home: Path,
    corpora_root: Path | None = None,
    extra: Mapping[str, str] | None = None,
    strip_host_vars: bool = False,
    removals: Sequence[str] = (),
) -> dict[str, str]:
    """Construct an isolated environment with zero PYTHONPATH=src leakage."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["MINDIE_CONFIG_HOME"] = str(config_home)
    env["MINDIE_DATA_HOME"] = str(data_home)
    env["MINDIE_DIAGNOSTICS_ROOT"] = str(data_home / "diagnostics")
    env["MINDIE_DISABLE_UPDATE_CHECK"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if corpora_root is not None:
        env["MINDIE_KB_FEEDS_ROOT"] = str(corpora_root)
    if strip_host_vars:
        for key in list(env):
            if key.startswith(("CLAUDE_", "CODEX_")):
                env[key] = ""
    if removals:
        for key in removals:
            env.pop(key, None)
    if extra:
        env.update(extra)
    return env


def _build_minimal_png_bytes() -> bytes:
    """Generate a valid deterministic 2x2 RGBA PNG purely via stdlib zlib/struct."""
    sig = b"\x89PNG\r\n\x1a\n"

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 6, 0, 0, 0)
    raw_rows = b"\x00" + (b"\x70\x45\xf5\xff" * 2) + b"\x00" + (b"\x20\xa0\x80\xff" * 2)
    idat = zlib.compress(raw_rows, level=6)
    return sig + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _build_minimal_safetensors(path: Path) -> None:
    """Create a tiny valid safetensors file for zero-load 8-byte header validation."""
    header = {
        "__metadata__": {"format": "pt", "patrol": "synthetic"},
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]},
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + (b"\x00" * 32))


def _resolve_host_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for prefix in ("/opt/homebrew/bin", "/usr/local/bin"):
        candidate = Path(prefix) / name
        if candidate.is_file():
            return str(candidate)
    return name


# ---------------------------------------------------------------------------
# Patrol Data Transfer Objects (DTOs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PatrolConfig:
    """Immutable CLI configuration for an 8-host modular live patrol run."""

    target_tag: str
    groups: tuple[HostId, ...]
    suite: SuiteId
    remote_host: str
    remote_container: str | None = None
    dsh_remote_host: str | None = None
    dsh_remote_container: str | None = None
    secondary_probe_host: str | None = None
    repo_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    corpora_root: Path | None = None
    out_json: Path | None = None
    out_md: Path | None = None
    dry_run: bool = False
    keep_temp: bool = False
    concurrency: str = "auto"
    case_filter: tuple[str, ...] = ()
    reuse_venv_python: Path | None = None
    endpoints_source: Path | None = None
    machines_source: Path | None = None
    host_overrides: Mapping[HostId, str] = field(default_factory=dict)
    container_overrides: Mapping[HostId, str | None] = field(default_factory=dict)

    def host_for(self, group: HostId) -> str:
        override = self.host_overrides.get(group)
        if override:
            return override
        if group == "dsh" and self.dsh_remote_host:
            return self.dsh_remote_host
        return self.remote_host

    def container_for(self, group: HostId) -> str | None:
        if group in self.container_overrides:
            return self.container_overrides[group]
        if group == "dsh" and self.dsh_remote_container is not None:
            return self.dsh_remote_container
        return self.remote_container


@dataclass(frozen=True, slots=True)
class GroupWorkspace:
    """Isolated per-group (or per-case) config, data home, sandbox prefix, and launch spec."""

    group: HostId
    host_alias: str
    container_alias: str | None
    config_home: Path
    data_home: Path
    remote_sandbox: str
    remote_hq_dir: str
    codex_cli_prefix: tuple[str, ...] = ()
    dsh_patch_path: Path | None = None
    dsh_host_mjs_path: Path | None = None
    dsh_cli_prefix: tuple[str, ...] = ()
    launch_spec: Any | None = None


@dataclass(slots=True)
class PatrolEnvironment:
    """Provisioned isolated environment for a patrol execution."""

    run_id: str
    work_dir: Path
    target_tag: str
    target_commit: str
    extracted_src: Path
    wheel_path: Path | None
    venv_python: Path
    venv_cli: Path
    corpora_root: Path | None
    corpora_bundle: Path | None
    groups: dict[HostId, GroupWorkspace]
    extra_remote_sandboxes: dict[HostId, list[str]] = field(default_factory=dict)
    owns_work_dir: bool = True


@dataclass(frozen=True, slots=True)
class CaseResult:
    """Structured per-case execution record matching `mindie-live-patrol/2` battle-report schema."""

    case_id: str
    status: CaseStatus
    execution_mode: str
    duration_ms: float
    exact_command: str
    mcp_tools_called: tuple[str, ...]
    evidence_summary: str
    defect_ids: tuple[str, ...] = ()
    oracle_verdict: OracleVerdict | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "case_id": self.case_id,
            "status": self.status,
            "execution_mode": self.execution_mode,
            "duration_ms": round(self.duration_ms, 2),
            "exact_command": sanitize_text(self.exact_command),
            "mcp_tools_called": list(self.mcp_tools_called),
            "evidence_summary": sanitize_text(self.evidence_summary),
            "defect_ids": list(self.defect_ids),
        }
        if self.oracle_verdict is not None:
            payload["oracle_verdict"] = self.oracle_verdict.to_dict()
        return payload


@dataclass(frozen=True, slots=True)
class DefectRecord:
    """Structured defect entry emitted on real patrol failures."""

    id: str
    severity: Literal["P0", "P1", "P2"]
    case_id: str
    host_group: str
    exact_command: str
    observed_output: str
    expected: str
    suspected_module: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "severity": self.severity,
            "case_id": self.case_id,
            "host_group": self.host_group,
            "exact_command": sanitize_text(self.exact_command),
            "observed_output": sanitize_text(self.observed_output)[:1000],
            "expected": sanitize_text(self.expected),
            "suspected_module": self.suspected_module,
        }


# ---------------------------------------------------------------------------
# Isolation Builders: Git Commit, Clean Wheel, Venv, Offline Corpora, Machines
# ---------------------------------------------------------------------------


def resolve_git_commit(repo_root: Path, ref: str) -> str:
    """Resolve a git tag/ref to its full 40-char commit SHA."""
    rc, out, err, _ = _run_cmd(
        ["git", "-C", str(repo_root), "rev-parse", f"{ref}^{{commit}}"],
        timeout_s=15.0,
    )
    if rc != 0:
        raise RuntimeError(
            f"Failed to resolve git ref {ref!r} in {repo_root}: {sanitize_text(err.strip())}"
        )
    return out.strip()


def build_clean_wheel_from_archive(
    repo_root: Path,
    target_tag: str,
    work_dir: Path,
) -> tuple[Path, Path]:
    """Archive `<target_tag>` via `git archive` and build a clean wheel inside `work_dir`."""
    src_dir = work_dir / "src"
    dist_dir = work_dir / "dist"
    archive_tar = work_dir / "source.tar"
    src_dir.mkdir(parents=True, exist_ok=True)
    dist_dir.mkdir(parents=True, exist_ok=True)

    rc, _, err, _ = _run_cmd(
        ["git", "-C", str(repo_root), "archive", "--format=tar", "-o", str(archive_tar), target_tag],
        timeout_s=60.0,
    )
    if rc != 0:
        raise RuntimeError(
            f"git archive failed for {target_tag!r}: {sanitize_text(err.strip())}"
        )

    with tarfile.open(archive_tar, "r:") as tf:
        tf.extractall(src_dir, filter="data")

    # Avoid unsigned `uv venv` Rust trampolines blocked by Windows 11 Smart App Control (WinError 4551).
    uv_bin = None if sys.platform == "win32" else shutil.which("uv")
    if uv_bin:
        build_cmd = [uv_bin, "build", "--wheel", "--out-dir", str(dist_dir), str(src_dir)]
    else:
        build_cmd = [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--wheel-dir",
            str(dist_dir),
            str(src_dir),
        ]

    rc, _, err, _ = _run_cmd(build_cmd, cwd=work_dir, timeout_s=180.0)
    if rc != 0:
        raise RuntimeError(f"Wheel build failed: {sanitize_text(err.strip())}")

    wheels = sorted(dist_dir.glob("mindie_agent-*.whl"))
    if not wheels:
        raise RuntimeError(f"No mindie_agent wheel found in {dist_dir}")
    return src_dir, wheels[-1]


def install_wheel_into_clean_venv(wheel_path: Path, venv_dir: Path) -> tuple[Path, Path]:
    """Create a fresh venv and install the built wheel cleanly (no editable/PYTHONPATH=src)."""
    # Avoid unsigned `uv venv` Rust trampolines blocked by Windows 11 Smart App Control (WinError 4551).
    uv_bin = None if sys.platform == "win32" else shutil.which("uv")
    if uv_bin:
        rc, _, err, _ = _run_cmd(
            [uv_bin, "venv", "--python", sys.executable, str(venv_dir)],
            timeout_s=60.0,
        )
        if rc != 0:
            raise RuntimeError(f"uv venv failed: {sanitize_text(err.strip())}")
        venv_py = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        rc, _, err, _ = _run_cmd(
            [uv_bin, "pip", "install", "--python", str(venv_py), str(wheel_path)],
            timeout_s=180.0,
        )
        if rc != 0:
            raise RuntimeError(f"uv pip install wheel failed: {sanitize_text(err.strip())}")
    else:
        rc, _, err, _ = _run_cmd([sys.executable, "-m", "venv", str(venv_dir)], timeout_s=60.0)
        if rc != 0:
            raise RuntimeError(f"python -m venv failed: {sanitize_text(err.strip())}")
        venv_py = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        rc, _, err, _ = _run_cmd(
            [str(venv_py), "-m", "pip", "install", "--quiet", str(wheel_path)],
            timeout_s=180.0,
        )
        if rc != 0:
            raise RuntimeError(f"pip install wheel failed: {sanitize_text(err.strip())}")

    cli_name = "Scripts/mindie-agent.exe" if sys.platform == "win32" else "bin/mindie-agent"
    return venv_py, venv_dir / cli_name


def create_offline_corpora_bundle(corpora_root: Path, out_bundle: Path) -> Path:
    """Package ONLY corpus-manifest.json, nodes/, vocab/, evidence/ into an offline tarball."""
    missing = [name for name in CORPORA_BUNDLE_ENTRIES if not (corpora_root / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Corpora root {corpora_root} missing required entries: {', '.join(missing)}"
        )
    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_bundle, "w:gz") as tf:
        for entry in CORPORA_BUNDLE_ENTRIES:
            tf.add(corpora_root / entry, arcname=entry)
    return out_bundle


def _infer_chip_family(alias: str) -> str:
    lower = alias.lower()
    if "a5" in lower:
        return "A5"
    if "a3" in lower:
        return "A3"
    if "a2" in lower:
        return "A2"
    if "310p" in lower:
        return "310P"
    return "unknown"


def seed_isolated_machines_json(
    dest_config_home: Path,
    *,
    endpoints_source: Path | None = None,
    machines_source: Path | None = None,
    default_alias: str | None = None,
) -> Path:
    """Seed isolated `machines.json` read-only from `~/.mindie/endpoints.json` (and optional `machines.json`).

    Strictly read-only on user files; never logs or prints IP addresses or credentials.
    """
    dest_config_home.mkdir(parents=True, exist_ok=True)
    dest_path = dest_config_home / "machines.json"
    ep_path = (
        endpoints_source
        if endpoints_source is not None
        else (Path.home() / ".mindie" / "endpoints.json")
    )
    mach_path = (
        machines_source
        if machines_source is not None
        else (Path.home() / ".mindie" / "machines.json")
    )

    machines: dict[str, dict[str, Any]] = {}
    chosen_default: str | None = default_alias

    if ep_path.is_file():
        raw = json.loads(ep_path.read_text(encoding="utf-8"))
        eps = raw.get("endpoints", {}) if isinstance(raw, dict) else {}
        if (
            chosen_default is None
            and isinstance(raw, dict)
            and isinstance(raw.get("default_alias"), str)
        ):
            chosen_default = raw["default_alias"]
        if isinstance(eps, dict):
            now_iso = _utc_now()
            for alias, entry in eps.items():
                if not isinstance(alias, str) or not isinstance(entry, dict):
                    continue
                host_val = str(entry.get("host") or "").strip()
                if not host_val:
                    continue
                rec: dict[str, Any] = {
                    "ssh_host": host_val,
                    "ssh_port": int(entry.get("port") or 22),
                    "ssh_user": str(entry.get("user") or "root"),
                    "auth_ref": "ssh-key:default",
                    "machine_type": _infer_chip_family(alias),
                    "soc_name": "",
                    "tags": [_infer_chip_family(alias).lower(), "seeded-readonly"],
                    "updated_at": now_iso,
                }
                if isinstance(entry.get("container"), dict):
                    rec["container"] = dict(entry["container"])
                machines[alias] = rec

    if mach_path.is_file():
        raw_m = json.loads(mach_path.read_text(encoding="utf-8"))
        existing = raw_m.get("machines", {}) if isinstance(raw_m, dict) else {}
        if isinstance(existing, dict):
            for alias, entry in existing.items():
                if isinstance(alias, str) and isinstance(entry, dict):
                    machines[alias] = dict(entry)

    payload: dict[str, Any] = {
        "schema_version": "mindie-machines/2",
        "default_alias": chosen_default or (sorted(machines)[0] if machines else None),
        "machines": machines,
    }
    dest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest_path


def _default_corpora_root(repo_root: Path, configured: Path | None) -> Path | None:
    if configured is not None:
        return configured
    env_val = os.environ.get("MINDIE_PATROL_CORPORA", "").strip()
    if env_val:
        return Path(env_val)
    sibling = repo_root.parent / "mindie-corpora"
    return sibling if sibling.is_dir() else None


# ---------------------------------------------------------------------------
# Direct MCP NDJSON Client & Structured JSONL Tool-Call Parser
# ---------------------------------------------------------------------------


class McpStdioClient:
    """Bounded NDJSON JSON-RPC 2.0 client against isolated `python -m mindie_agent.mcp`."""

    def __init__(
        self,
        *,
        venv_python: Path,
        host_flag: str,
        env: Mapping[str, str],
        cwd: Path,
    ) -> None:
        self._cmd = [
            str(venv_python),
            "-B",
            "-X",
            "utf8",
            "-m",
            "mindie_agent.mcp",
            "--host",
            host_flag,
        ]
        self._env = dict(env)
        self._cwd = cwd
        self._proc: subprocess.Popen[bytes] | None = None
        self._next_id = 1
        self._responses: dict[int, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def __enter__(self) -> McpStdioClient:
        kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "cwd": str(self._cwd),
            "env": self._env,
        }
        flags = _win_creationflags()
        if flags:
            kwargs["creationflags"] = flags
        self._proc = subprocess.Popen(self._cmd, **kwargs)
        self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "mindie-live-patrol", "version": "0.2.0"},
            },
            timeout_s=15.0,
        )
        self.notify("notifications/initialized", {})
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        except TimeoutError:
            raise
        except OSError:
            pass

    def notify(self, method: str, params: Mapping[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("MCP stdio client is not started")
        line = (
            json.dumps({"jsonrpc": "2.0", "method": method, "params": dict(params)}) + "\n"
        ).encode("utf-8")
        with self._lock:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()

    def send_request(self, method: str, params: Mapping[str, Any] | None = None) -> int:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("MCP stdio client is not started")
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                payload["params"] = dict(params)
            self._proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        return req_id

    def wait_response(self, req_id: int, *, timeout_s: float = 30.0) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("MCP stdio client is not started")
        deadline = time.monotonic() + timeout_s
        stdout = self._proc.stdout
        while True:
            if req_id in self._responses:
                return self._responses.pop(req_id)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for MCP response id={req_id} after {timeout_s}s"
                )
            if sys.platform != "win32":
                ready, _, _ = select.select([stdout], [], [], min(remaining, 0.5))
                if not ready:
                    continue
            raw_line = stdout.readline()
            if not raw_line:
                err_txt = ""
                if self._proc.stderr is not None:
                    err_txt = self._proc.stderr.read().decode("utf-8", "replace")
                raise RuntimeError(
                    f"MCP server exited before response id={req_id}: {_snippet(err_txt, 300)}"
                )
            msg = json.loads(raw_line.decode("utf-8-sig"))
            msg_id = msg.get("id")
            if isinstance(msg_id, int):
                self._responses[msg_id] = msg

    def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        req_id = self.send_request(method, params)
        return self.wait_response(req_id, timeout_s=timeout_s)

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        return self.request(
            "tools/call",
            {"name": name, "arguments": dict(arguments)},
            timeout_s=timeout_s,
        )


def _extract_tool_text(resp: Mapping[str, Any]) -> tuple[bool, str, list[dict[str, Any]]]:
    """Return `(is_error, joined_text, raw_content_blocks)` from a JSON-RPC tools/call response."""
    if "error" in resp:
        return True, json.dumps(resp["error"], ensure_ascii=False), []
    result = resp.get("result")
    if not isinstance(result, Mapping):
        return True, json.dumps(resp, ensure_ascii=False), []
    is_error = bool(result.get("isError", False))
    blocks = result.get("content")
    block_list = [b for b in blocks if isinstance(b, dict)] if isinstance(blocks, list) else []
    texts = [str(b.get("text", "")) for b in block_list if b.get("type") == "text"]
    return is_error, "\n".join(texts), block_list


_TOOL_CALL_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "mcp_tool_call",
        "tool_call",
        "tool_use",
        "function_call",
        "tool_call_start",
        "tool.call",
    }
)


def _normalize_mcp_tool_name(raw_name: Any) -> str | None:
    """Normalize a structured MCP tool-call name to a known MindIE-Agent MCP tool or None."""
    if not isinstance(raw_name, str):
        return None
    name = raw_name.strip()
    if not name:
        return None
    if name in KNOWN_MCP_TOOL_NAMES:
        return name
    for sep in ("__", ":", "/", "."):
        if sep in name:
            tail = name.rsplit(sep, 1)[-1]
            if tail in KNOWN_MCP_TOOL_NAMES:
                return tail
    return None


def _extract_tool_name_candidates(call: Mapping[str, Any]) -> list[Any]:
    """Collect explicit tool-name fields from a structured tool-call object."""
    candidates: list[Any] = [
        call.get("tool"),
        call.get("tool_name"),
        call.get("toolName"),
        call.get("name"),
    ]
    tool_obj = call.get("tool")
    if isinstance(tool_obj, Mapping):
        candidates.append(tool_obj.get("name"))
    fn = call.get("function")
    if isinstance(fn, Mapping):
        candidates.append(fn.get("name"))
    return candidates


def _collect_tool_calls_from_node(node: Any, out: list[str], seen: set[str]) -> None:
    """Walk structured JSONL event nodes without regex-scanning arbitrary text fields."""
    if isinstance(node, list):
        for item in node:
            _collect_tool_calls_from_node(item, out, seen)
        return
    if not isinstance(node, Mapping):
        return

    node_type = str(node.get("type") or node.get("event") or "").strip().lower()
    if node_type in _TOOL_CALL_EVENT_TYPES:
        for cand in _extract_tool_name_candidates(node):
            normalized = _normalize_mcp_tool_name(cand)
            if normalized is not None and normalized not in seen:
                seen.add(normalized)
                out.append(normalized)

    tool_calls = node.get("tool_calls")
    if isinstance(tool_calls, list):
        for call in tool_calls:
            if not isinstance(call, Mapping):
                continue
            for cand in _extract_tool_name_candidates(call):
                normalized = _normalize_mcp_tool_name(cand)
                if normalized is not None and normalized not in seen:
                    seen.add(normalized)
                    out.append(normalized)

    for container_key in (
        "item",
        "data",
        "message",
        "delta",
        "payload",
        "content",
        "items",
        "events",
        "choices",
    ):
        child = node.get(container_key)
        if isinstance(child, (Mapping, list)):
            _collect_tool_calls_from_node(child, out, seen)


def _extract_mcp_tools_from_jsonl(raw_stdout: str) -> tuple[str, ...]:
    """Parse structured MCP tool-call events from headless host CLI JSONL output."""
    found: list[str] = []
    seen: set[str] = set()
    for line in raw_stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        _collect_tool_calls_from_node(obj, found, seen)
    return tuple(found)
