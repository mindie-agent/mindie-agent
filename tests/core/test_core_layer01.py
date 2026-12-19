# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0/1 unit tests for Wave 0 core T0/T1 modules and frozen core/api.py contract."""

from __future__ import annotations

import ast
import dataclasses
import json
import os
import sqlite3
import struct
import sys
import time
from pathlib import Path

import mindie_agent
import mindie_agent.core as core_pkg
import pytest
from mindie_agent.core import (
    host_spec,
    locks,
    observability,
    outcome,
    platform,
    process,
    result,
    runtime,
    safetensors_header,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = REPO_ROOT / "mindie_agent" / "core"

FROZEN_API_EXPORTS: dict[str, set[str]] = {
    "outcome": {
        "Deadline",
        "DrvFSUnsupportedError",
        "EffectState",
        "ExitCode",
        "LockContentionError",
        "MindieCoreError",
        "OutcomeState",
        "PreconditionError",
        "StateCorruptError",
        "SubmissionState",
        "TimeoutBudgetError",
    },
    "platform": {
        "LocalRamCheckResult",
        "PlatformKind",
        "check_local_ram_circuit_breaker",
        "check_win_path_budget",
        "current_platform",
        "is_pe_binary",
        "is_subpath",
        "is_win_long_paths_enabled",
        "is_windowsapps_stub",
        "is_wsl_drvfs",
        "is_wsl_windows_shim",
        "path_identity",
        "register_platform_degraded_hook",
        "resolve_cache_home",
        "resolve_config_home",
        "resolve_data_home",
        "resolve_diagnostics_root",
        "resolve_git",
        "sqlite_file_uri",
        "strip_extended_path_prefix",
        "to_win_extended_path",
        "verify_pe32_gui_subsystem",
        "which_native",
    },
    "safetensors_header": {
        "SafetensorsHeaderInfo",
        "TensorMeta",
        "read_safetensors_header",
    },
    "result": {
        "CancellationToken",
        "DegradedReason",
        "InputRepairHint",
        "RequestContext",
        "SpillPointer",
        "StartupErrorEnvelope",
        "ToolResult",
        "attach_degraded_reason",
        "attach_receipt_warning",
    },
    "locks": {
        "DEFAULT_LOCK_TIMEOUT_S",
        "FileLock",
        "GenerationLease",
        "acquire_generation_lease",
        "is_generation_in_use",
        "register_lock_wait_hook",
        "try_singleflight_lock",
    },
    "host_spec": {
        "CapacityLimits",
        "HostSpec",
        "capacity_limits",
        "detect_host_spec",
        "normalize_a3_dual_die_phy_ids",
    },
    "runtime": {
        "RuntimeVersionInfo",
        "check_version_specifier",
        "is_monotonic_upgrade",
        "platform_abi_key",
        "runtime_version_info",
    },
    "observability": {
        "DiagnosticSink",
        "OpTraceCollector",
        "OpTraceSnapshot",
        "ProtocolStreams",
        "SpanContext",
        "TraceSink",
        "attach_domain_telemetry",
        "emit_event",
        "generate_op_id",
        "get_active_trace",
        "phase_timer",
        "protocol_streams",
        "record_degraded",
        "record_lock_wait",
        "record_phase_ms",
        "record_subprocess_exec",
        "register_diagnostic_sink",
        "register_trace_sink",
        "set_trace_outcome",
        "start_span",
        "trace_operation",
    },
    "process": {
        "OwnedProcess",
        "ProcessOutcome",
        "ProcessSpec",
        "ProcessStartSignature",
        "SpawnSpec",
        "new_cancellation_token",
        "pid_is_alive",
        "process_start_signature",
        "run_owned",
        "spawn_owned",
    },
    "sqlite": {
        "SqlitePolicy",
        "open_database",
        "readonly_snapshot_policy",
    },
    "io": {
        "BoundedReadResult",
        "SourceFingerprint",
        "atomic_write_bytes",
        "atomic_write_text",
        "pin_uv_cache_dir",
        "read_text_utf8",
        "read_text_utf8_sig",
        "retire_to_trash",
        "safe_extract_archive",
        "safe_read_bounded",
        "source_fingerprint",
        "sweep_trash",
    },
    "artifacts": {
        "RunArtifactRef",
        "RunManifest",
        "read_active_campaign",
        "read_run_manifest",
        "register_run_artifact",
        "resolve_run_manifest_path",
        "write_active_campaign",
        "write_run_manifest",
    },
    "redact": {
        "PemStreamState",
        "RedactionFinding",
        "RedactionResult",
        "redact_local",
        "redact_outbound",
        "resolve_gitleaks",
        "scan_source_files",
    },
    "consent": {
        "ConsentDecision",
        "ConsentRecord",
        "ConsentState",
        "ConsentTier",
        "evaluate_consent",
        "read_consent",
        "write_consent",
    },
    "elf64": {
        "ASCEND_META_PREFIX",
        "DEVICE_ELF_MACHINE",
        "HOST_ELF_MACHINES",
        "MAX_ELF_BYTES",
        "ElfInfo",
        "ElfKind",
        "ElfProgramSegment",
        "ElfSection",
        "ElfSymbol",
        "classify_elf64_target",
        "parse_elf64",
        "parse_elf64_symbols",
        "peek_elf64_header",
    },
}


def _build_minimal_pe(*, pe32_plus: bool, subsystem: int) -> bytes:
    """Build a minimal syntactically valid PE32 or PE32+ binary header in memory."""
    pe_offset = 0x80
    dos = bytearray(pe_offset)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, pe_offset)

    pe_sig = b"PE\x00\x00"
    opt_size = 0xF0 if pe32_plus else 0xE0
    coff = bytearray(20)
    struct.pack_into("<H", coff, 16, opt_size)

    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, 0x020B if pe32_plus else 0x010B)
    struct.pack_into("<H", opt, 68, subsystem)

    return bytes(dos) + pe_sig + bytes(coff) + bytes(opt)


def _write_safetensors(path: Path, header_obj: dict[str, object], payload_size: int) -> None:
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        if payload_size > 0:
            fh.seek(8 + len(header_bytes) + payload_size - 1)
            fh.write(b"\x00")


# =============================================================================
# 1. Package Init & core/outcome.py
# =============================================================================


@pytest.mark.tier0
def test_package_metadata_and_lazy_core_init() -> None:
    assert mindie_agent.__version__ == "0.2.0"
    assert core_pkg.__all__ == ()
    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules


@pytest.mark.tier0
def test_outcome_enums_and_exit_codes() -> None:
    assert [s.value for s in outcome.OutcomeState] == ["succeeded", "failed", "unknown"]
    assert [s.value for s in outcome.SubmissionState] == [
        "not_sent",
        "in_flight",
        "committed",
        "uncertain",
    ]
    assert outcome.ExitCode.OK == 0
    assert outcome.ExitCode.RUNTIME_ERROR == 1
    assert outcome.ExitCode.USAGE_ERROR == 2
    assert outcome.ExitCode.DOMAIN_GATE_3 == 3
    assert outcome.ExitCode.DOMAIN_GATE_4 == 4
    assert outcome.ExitCode.PRECONDITION_DENIED == 10
    assert outcome.ExitCode.UNCERTAIN == 11
    assert outcome.ExitCode.LOCK_DEFERRED == 11
    assert outcome.ExitCode.CANCELLED == 130


@pytest.mark.tier0
def test_core_exception_hierarchy() -> None:
    drv = outcome.DrvFSUnsupportedError(Path("/mnt/c/work"), "drvfs")
    assert isinstance(drv, outcome.MindieCoreError)
    assert drv.error_code == "DRVFS_UNSUPPORTED"
    assert drv.reportable is False
    assert drv.exit_code is outcome.ExitCode.PRECONDITION_DENIED
    assert drv.path == Path("/mnt/c/work")
    assert drv.mount_fs == "drvfs"

    lck = outcome.LockContentionError(Path("/tmp/x.lock"))
    assert isinstance(lck, outcome.MindieCoreError)
    assert lck.error_code == "LOCK_DEFERRED"
    assert lck.reportable is False
    assert lck.exit_code is outcome.ExitCode.LOCK_DEFERRED
    assert lck.lock_path == Path("/tmp/x.lock")

    pre = outcome.PreconditionError("RAM_LOW", "Not enough RAM", "Use --target auto")
    assert pre.error_code == "RAM_LOW"
    assert pre.reportable is False
    assert pre.exit_code is outcome.ExitCode.PRECONDITION_DENIED

    tbe = outcome.TimeoutBudgetError("bad budget")
    assert tbe.error_code == "TIMEOUT_BUDGET_INVALID"
    assert tbe.reportable is True
    assert tbe.exit_code is outcome.ExitCode.USAGE_ERROR


@pytest.mark.tier0
def test_deadline_arithmetic_and_sub_deadline() -> None:
    now = time.monotonic()
    dl = outcome.Deadline(deadline_monotonic=now + 60.0, cleanup_grace_s=5.0)
    assert dl.remaining_s(now=now) == pytest.approx(60.0)
    assert dl.is_expired(now=now) is False
    assert dl.is_expired(now=now + 60.0) is True
    assert dl.remaining_s(now=now + 70.0) == 0.0

    # Valid budget invariant
    outcome.Deadline.assert_budget_invariant(660.0, [600.0], cleanup_grace_s=60.0)
    outcome.Deadline.assert_budget_invariant(35.0, [10.0, 20.0], cleanup_grace_s=5.0)

    # Violations
    with pytest.raises(outcome.TimeoutBudgetError):
        outcome.Deadline.assert_budget_invariant(20.0, [18.0], cleanup_grace_s=5.0)
    with pytest.raises(outcome.TimeoutBudgetError):
        outcome.Deadline.assert_budget_invariant(20.0, [10.0], cleanup_grace_s=4.0)
    with pytest.raises(outcome.TimeoutBudgetError):
        outcome.Deadline.assert_budget_invariant(20.0, [-1.0], cleanup_grace_s=5.0)
    with pytest.raises(outcome.TimeoutBudgetError):
        outcome.Deadline.from_timeout(-1.0)
    with pytest.raises(outcome.TimeoutBudgetError):
        outcome.Deadline.from_timeout(float("nan"))

    # sub_deadline normal & shrinking & rejection
    outer = outcome.Deadline.from_timeout(20.0, cleanup_grace_s=5.0)
    child_ok = outer.sub_deadline(10.0, cleanup_grace_s=5.0)
    assert child_ok.deadline_monotonic <= outer.deadline_monotonic - 5.0
    assert child_ok.remaining_s() <= 10.1

    child_shrunk = outer.sub_deadline(100.0, cleanup_grace_s=5.0)
    assert child_shrunk.deadline_monotonic == pytest.approx(outer.deadline_monotonic - 5.0, abs=0.05)

    tight = outcome.Deadline.from_timeout(3.0, cleanup_grace_s=5.0)
    with pytest.raises(outcome.TimeoutBudgetError):
        tight.sub_deadline(2.0, cleanup_grace_s=5.0)


# =============================================================================
# 2. core/result.py
# =============================================================================


@pytest.mark.tier0
def test_result_envelope_receipt_honesty_and_startup_error() -> None:
    hint = result.InputRepairHint(
        field="target",
        problem="Unknown target",
        expected="Registered machine name or 'auto'",
        suggestion="Run mindie-agent coord list",
        example="--target auto",
    )
    ok_res: result.ToolResult[dict[str, int]] = result.ToolResult(
        outcome=outcome.OutcomeState.SUCCEEDED,
        op_id="op_1234",
        payload={"rc": 1},
        input_repair=(hint,),
    )
    assert ok_res.schema == "mindie.result/1"
    assert ok_res.is_error is False
    assert ok_res.exit_code is outcome.ExitCode.OK

    # Receipt Honesty on SUCCEEDED
    warned = result.attach_receipt_warning(ok_res, "local journal write failed: EACCES")
    assert warned.outcome is outcome.OutcomeState.SUCCEEDED
    assert warned.is_error is False
    assert warned.exit_code is outcome.ExitCode.OK
    assert warned.receipt_unconfirmed is True
    assert warned.receipt_warning == "local journal write failed: EACCES"

    # Receipt Honesty must not flip FAILED or UNKNOWN into OK
    failed_res: result.ToolResult[None] = result.ToolResult(
        outcome=outcome.OutcomeState.FAILED,
        op_id="op_fail",
        is_error=True,
        exit_code=outcome.ExitCode.RUNTIME_ERROR,
        error_code="SSH_FAILED",
    )
    assert result.attach_receipt_warning(failed_res, "ignored") is failed_res

    # RequestContext
    ctx = result.RequestContext(
        op_id="op_ctx",
        deadline=outcome.Deadline.from_timeout(30.0),
        surface="mcp",
        host_id="codex",
    )
    assert ctx.surface == "mcp"

    # StartupErrorEnvelope single-line JSON
    env = result.StartupErrorEnvelope(
        error_code="DRVFS_UNSUPPORTED",
        message="line1\nline2",
        remediation="Move data home off /mnt/c",
        active_generation="gen-001",
        platform=platform.PlatformKind.WSL2,
    )
    line = env.to_json_line()
    assert "\n" not in line
    decoded = json.loads(line)
    assert decoded["schema"] == "mindie-startup-error/1"
    assert decoded["error_code"] == "DRVFS_UNSUPPORTED"
    assert decoded["message"] == "line1\nline2"
    assert decoded["platform"] == "wsl2"
    assert decoded["reportable"] is False


# =============================================================================
# 3. core/platform.py
# =============================================================================


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="Mountinfo fixtures use POSIX paths")
def test_wsl_drvfs_detection_and_mount_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mnt_c = tmp_path / "mnt_c"
    mnt_c_native = mnt_c / "native_bind"
    mnt_c_space = tmp_path / "mnt with space"
    mnt_c_native.mkdir(parents=True)
    mnt_c_space.mkdir(parents=True)

    real_root = os.path.realpath(str(tmp_path))
    real_mnt_c = os.path.realpath(str(mnt_c))
    real_native = os.path.realpath(str(mnt_c_native))
    real_space = os.path.realpath(str(mnt_c_space)).replace(" ", r"\040")

    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        "\n".join(
            [
                f"22 1 8:16 / {real_root} rw,relatime - ext4 /dev/sdb rw",
                f"30 22 0:42 / {real_mnt_c} rw,noatime - drvfs C:\\\\ rw",
                f"31 30 8:16 / {real_native} rw,relatime - ext4 /dev/sdb rw",
                f"32 22 0:43 / {real_space} rw,noatime - 9p D:\\\\ rw",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


    monkeypatch.delenv("WSL_DISTRO_NAME", raising=False)
    if platform.current_platform() is not platform.PlatformKind.WSL2:
        assert not platform.is_wsl_drvfs(mnt_c / "file.db", mountinfo_path=mountinfo)

    # WSL2 enabled -> longest prefix match + octal space unescape
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu-24.04")
    assert platform.is_wsl_drvfs(mnt_c / "file.db", mountinfo_path=mountinfo) is True
    assert platform.is_wsl_drvfs(mnt_c_native / "file.db", mountinfo_path=mountinfo) is False
    assert platform.is_wsl_drvfs(mnt_c_space / "file.db", mountinfo_path=mountinfo) is True
    assert platform.is_wsl_drvfs(tmp_path / "local.db", mountinfo_path=mountinfo) is False

    # Updated mount metadata changes the classification on the next probe.
    mountinfo.write_text(
        f"22 1 8:16 / {real_root} rw,relatime - ext4 /dev/sdb rw\n",
        encoding="utf-8",
    )
    assert platform.is_wsl_drvfs(mnt_c / "file.db", mountinfo_path=mountinfo) is False


@pytest.mark.tier1
def test_windowsapps_stub_pe_binary_and_pe32_gui(tmp_path: Path) -> None:
    winapps_dir = tmp_path / "Microsoft" / "WindowsApps"
    winapps_dir.mkdir(parents=True)

    zero_stub = winapps_dir / "python3.exe"
    zero_stub.write_bytes(b"")
    assert platform.is_windowsapps_stub(zero_stub) is True

    real_in_winapps = winapps_dir / "real.exe"
    real_in_winapps.write_bytes(b"MZ" + b"\x00" * 64)
    assert platform.is_windowsapps_stub(real_in_winapps) is False

    symlink_stub = winapps_dir / "link.exe"
    symlink_stub.symlink_to(real_in_winapps)
    assert platform.is_windowsapps_stub(symlink_stub) is True

    outside_empty = tmp_path / "empty.bin"
    outside_empty.write_bytes(b"")
    assert platform.is_windowsapps_stub(outside_empty) is False

    # PE magic + PE32 / PE32+ GUI vs CUI checks
    pe32_gui = tmp_path / "gui32.exe"
    pe32_gui.write_bytes(_build_minimal_pe(pe32_plus=False, subsystem=2))
    assert platform.is_pe_binary(pe32_gui) is True
    assert platform.verify_pe32_gui_subsystem(pe32_gui) is True

    pe64_gui = tmp_path / "gui64.exe"
    pe64_gui.write_bytes(_build_minimal_pe(pe32_plus=True, subsystem=2))
    assert platform.is_pe_binary(pe64_gui) is True
    assert platform.verify_pe32_gui_subsystem(pe64_gui) is True

    pe64_cui = tmp_path / "cui64.exe"
    pe64_cui.write_bytes(_build_minimal_pe(pe32_plus=True, subsystem=3))
    assert platform.is_pe_binary(pe64_cui) is True
    assert platform.verify_pe32_gui_subsystem(pe64_cui) is False

    elf_bin = tmp_path / "native_elf"
    elf_bin.write_bytes(b"\x7fELF\x02\x01\x01\x00")
    assert platform.is_pe_binary(elf_bin) is False
    assert platform.verify_pe32_gui_subsystem(elf_bin) is False
    assert platform.verify_pe32_gui_subsystem(tmp_path / "missing.exe") is False


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="WSL2 executable discovery uses Linux PATH semantics")
def test_which_native_filters_stubs_and_wsl_pe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:

    # 1. WindowsApps 0-byte stub skipped in favor of real native executable
    stub_dir = tmp_path / "WindowsApps"
    real_dir = tmp_path / "real_bin"
    stub_dir.mkdir()
    real_dir.mkdir()

    stub_tool = stub_dir / "mytool"
    stub_tool.write_bytes(b"")
    stub_tool.chmod(0o755)

    real_tool = real_dir / "mytool"
    real_tool.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    real_tool.chmod(0o755)

    monkeypatch.setenv("PATH", f"{stub_dir}{os.pathsep}{real_dir}")
    assert platform.which_native("mytool") == real_tool

    # 2. WSL2 skips MZ PE binary on DrvFS and picks native binary
    mnt_dir = tmp_path / "drvfs_bin"
    mnt_dir.mkdir()
    pe_tool = mnt_dir / "gittool"
    pe_tool.write_bytes(_build_minimal_pe(pe32_plus=True, subsystem=3))
    pe_tool.chmod(0o755)

    linux_tool = real_dir / "gittool"
    linux_tool.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    linux_tool.chmod(0o755)

    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        "1 0 0:1 / / rw - ext4 /dev/root rw\n"
        f"10 1 0:42 / {os.path.realpath(str(mnt_dir))} rw - drvfs C:\\\\ rw\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    monkeypatch.setenv("PATH", f"{mnt_dir}{os.pathsep}{real_dir}")

    assert platform.which_native("gittool", mountinfo_path=mountinfo) == linux_tool
    assert platform.which_native("nonexistent_binary_xyz") is None


@pytest.mark.tier1
def test_path_helpers_sqlite_uri_and_home_resolvers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert platform.strip_extended_path_prefix("\\\\?\\C:\\Work\\demo") == "C:\\Work\\demo"
    assert (
        platform.strip_extended_path_prefix("\\\\?\\UNC\\srv\\share\\a.db")
        == "\\\\srv\\share\\a.db"
    )
    assert platform.strip_extended_path_prefix("/tmp/plain") == "/tmp/plain"

    root = tmp_path / "root"
    inside = root / "sub" / "file.txt"
    sibling = tmp_path / "root2" / "file.txt"
    inside.parent.mkdir(parents=True)
    sibling.parent.mkdir(parents=True)
    inside.write_text("ok", encoding="utf-8")
    sibling.write_text("no", encoding="utf-8")
    escape_link = root / "escape"
    escape_link.symlink_to(sibling)

    assert platform.is_subpath(inside, root) is True
    assert platform.is_subpath(root, root) is True
    assert platform.is_subpath(sibling, root) is False
    assert platform.is_subpath(escape_link, root) is False
    assert platform.path_identity(root / "sub" / ".." / "sub" / "file.txt") == platform.path_identity(
        inside
    )

    # SQLite URI with special characters & actual sqlite3 roundtrip
    uri_special, escaped_special = ("&", "%26") if sys.platform == "win32" else ("?", "%3F")
    special_dir = tmp_path / f"dir #1 {uri_special} space"
    special_dir.mkdir()
    db_file = special_dir / "state%test.sqlite3"
    rw_uri = platform.sqlite_file_uri(db_file, readonly=False)
    ro_uri = platform.sqlite_file_uri(db_file, readonly=True)
    assert rw_uri.startswith("file:///")
    assert "%23" in rw_uri and escaped_special in rw_uri and "%25" in rw_uri
    assert ro_uri.endswith("?mode=ro")

    conn = sqlite3.connect(rw_uri, uri=True)
    try:
        conn.execute("CREATE TABLE kv (k TEXT)")
        conn.execute("INSERT INTO kv VALUES ('ok')")
        conn.commit()
    finally:
        conn.close()

    ro_conn = sqlite3.connect(ro_uri, uri=True)
    try:
        assert ro_conn.execute("SELECT k FROM kv").fetchall() == [("ok",)]
    finally:
        ro_conn.close()

    # Windows URI formatting check
    assert (
        platform.sqlite_file_uri("\\\\?\\C:\\Work #1\\a.db", readonly=True)
        == "file:///C:/Work%20%231/a.db?mode=ro"
    )
    assert (
        platform.sqlite_file_uri("\\\\?\\UNC\\filesrv\\share\\a.db")
        == "file://filesrv/share/a.db"
    )

    # Default config/cache homes align with Stage 4 §3.1 (~/.mindie and $MINDIE_DATA_HOME/cache)
    dat = tmp_path / "dat_override"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(dat))
    monkeypatch.delenv("MINDIE_CONFIG_HOME", raising=False)
    monkeypatch.delenv("MINDIE_CACHE_HOME", raising=False)
    assert platform.resolve_config_home() == Path.home() / ".mindie"
    assert platform.resolve_cache_home() == dat / "cache"

    # Directory resolvers respect MINDIE_* env overrides without creating dirs
    cfg = tmp_path / "cfg_override"
    cac = tmp_path / "cac_override"
    dia = tmp_path / "dia_override"
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(cfg))
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(cac))
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(dia))
    assert platform.resolve_config_home() == cfg
    assert platform.resolve_data_home() == dat
    assert platform.resolve_cache_home() == cac
    assert platform.resolve_diagnostics_root() == dia
    assert not cfg.exists() and not dat.exists() and not cac.exists() and not dia.exists()


@pytest.mark.tier0
def test_local_ram_circuit_breaker(tmp_path: Path) -> None:
    ok_res = platform.check_local_ram_circuit_breaker(min_available_bytes=1)
    assert ok_res.total_bytes > 0
    assert ok_res.available_bytes > 0
    if not ok_res.swap_saturated:
        assert ok_res.ok is True
        assert ok_res.remediation is None
    else:
        assert ok_res.ok is False
        assert "swap" in (ok_res.remediation or "").lower()

    trip_res = platform.check_local_ram_circuit_breaker(min_available_bytes=10**18)
    assert trip_res.ok is False
    assert "--target auto" in (trip_res.remediation or "")

    with pytest.raises(ValueError):
        platform.check_local_ram_circuit_breaker(min_available_bytes=-1)

    # Linux /proc/meminfo requires the measured available-memory counter.
    mi1 = tmp_path / "meminfo_avail"
    mi1.write_text("MemTotal:       16384000 kB\nMemAvailable:    4096000 kB\n", encoding="utf-8")
    assert platform._read_linux_meminfo(mi1) == (16384000 * 1024, 4096000 * 1024)

    mi2 = tmp_path / "meminfo_fallback"
    mi2.write_text(
        "MemTotal:       8000000 kB\nMemFree:        1000000 kB\n"
        "Buffers:         500000 kB\nCached:         1500000 kB\n",
        encoding="utf-8",
    )
    with pytest.raises(platform.PlatformProbeError, match="MemAvailable") as missing:
        platform._read_linux_meminfo(mi2)
    assert missing.value.error_code == "PHYSICAL_MEMORY_PROBE_UNAVAILABLE"


# =============================================================================
# 4. core/safetensors_header.py
# =============================================================================


@pytest.mark.tier1
def test_safetensors_header_zero_weight_io_and_validation(tmp_path: Path) -> None:
    st_file = tmp_path / "model.safetensors"
    # Simulate 256 MiB sparse weight payload while only header is read
    large_payload = 256 * 1024 * 1024
    header = {
        "__metadata__": {"format": "pt", "model": "ascend-test"},
        "layer0.weight": {"dtype": "BF16", "shape": [1024, 1024], "data_offsets": [0, 2097152]},
        "layer1.weight": {
            "dtype": "F16",
            "shape": [1024, 1024],
            "data_offsets": [2097152, 4194304],
        },
    }
    _write_safetensors(st_file, header, large_payload)

    info = safetensors_header.read_safetensors_header(st_file)
    assert info.file_bytes == 8 + info.header_bytes + large_payload
    assert dict(info.metadata) == {"format": "pt", "model": "ascend-test"}
    assert len(info.tensors) == 2
    assert info.tensors[0] == safetensors_header.TensorMeta(
        name="layer0.weight", dtype="BF16", shape=(1024, 1024), data_offsets=(0, 2097152)
    )
    assert info.total_tensor_bytes == 4194304

    # Header limit enforcement
    with pytest.raises(ValueError, match="max_header_bytes"):
        safetensors_header.read_safetensors_header(st_file, max_header_bytes=16)

    # Truncated file (<8 bytes)
    bad_short = tmp_path / "short.safetensors"
    bad_short.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="Truncated"):
        safetensors_header.read_safetensors_header(bad_short)

    # Out-of-bounds tensor offsets
    bad_bounds = tmp_path / "oob.safetensors"
    _write_safetensors(
        bad_bounds,
        {"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 9999]}},
        payload_size=16,
    )
    with pytest.raises(ValueError, match="out of bounds"):
        safetensors_header.read_safetensors_header(bad_bounds)

    # Zero header length
    bad_zero = tmp_path / "zero.safetensors"
    bad_zero.write_bytes(struct.pack("<Q", 0))
    with pytest.raises(ValueError, match="length 0"):
        safetensors_header.read_safetensors_header(bad_zero)


# =============================================================================
# 5. core/locks.py
# =============================================================================


@pytest.mark.tier1
def test_file_lock_never_unlinks_and_timeout_closes_fd(tmp_path: Path) -> None:
    lock_file = tmp_path / "sub" / "op.lock"
    with locks.FileLock(lock_file) as lk:
        assert lock_file.exists()
        ino_held = lock_file.stat().st_ino
        assert lk.lock_path == lock_file

        # Contended singleflight returns None
        assert locks.try_singleflight_lock(lock_file) is None

        # Contended timed FileLock raises LockContentionError and leaks zero FDs
        fd_dir = Path("/dev/fd")
        before_fds = len(list(fd_dir.iterdir())) if fd_dir.exists() else None
        short_dl = outcome.Deadline.from_timeout(0.05, cleanup_grace_s=0.0)
        with (
            pytest.raises(outcome.LockContentionError) as exc_info,
            locks.FileLock(lock_file, deadline=short_dl),
        ):
            raise AssertionError("Should not acquire contended lock")
        assert exc_info.value.reportable is False
        assert exc_info.value.exit_code is outcome.ExitCode.LOCK_DEFERRED
        if before_fds is not None:
            after_fds = len(list(fd_dir.iterdir()))
            assert after_fds <= before_fds

    # Lock file MUST NOT be unlinked and inode must remain stable
    assert lock_file.exists()
    assert lock_file.stat().st_ino == ino_held

    # Singleflight acquires once released and works cleanly with context manager
    sf = locks.try_singleflight_lock(lock_file)
    assert sf and sf.lock_path == lock_file
    with sf:
        assert locks.try_singleflight_lock(lock_file) is None
    assert lock_file.exists()
    assert lock_file.stat().st_ino == ino_held

    # Concurrent shared locks succeed together
    with locks.FileLock(lock_file, shared=True), locks.FileLock(lock_file, shared=True):
        assert locks.try_singleflight_lock(lock_file) is None


@pytest.mark.tier1
def test_generation_inuse_lease(tmp_path: Path) -> None:
    slot_dir = tmp_path / "gen-001"
    slot_dir.mkdir()
    inuse_file = slot_dir / ".inuse"

    # Read-only check must NOT create .inuse
    assert locks.is_generation_in_use(slot_dir) is False
    assert not inuse_file.exists()

    lease1 = locks.acquire_generation_lease(slot_dir, inheritable=True)
    try:
        assert os.get_inheritable(lease1.fd) is True
        assert inuse_file.exists()
        inuse_ino = inuse_file.stat().st_ino
        assert locks.is_generation_in_use(slot_dir) is True

        lease2 = locks.acquire_generation_lease(slot_dir, inheritable=False)
        try:
            assert os.get_inheritable(lease2.fd) is False
            assert locks.is_generation_in_use(slot_dir) is True
        finally:
            lease2.close()

        # Still held by lease1
        assert locks.is_generation_in_use(slot_dir) is True
    finally:
        lease1.close()

    # Released, .inuse still exists (never unlinked), and double close is safe
    assert locks.is_generation_in_use(slot_dir) is False
    assert inuse_file.exists()
    assert inuse_file.stat().st_ino == inuse_ino
    lease1.close()


# =============================================================================
# 6. core/host_spec.py
# =============================================================================


@pytest.mark.tier0
def test_host_spec_capacity_limits_and_a3_dual_die() -> None:
    spec = host_spec.detect_host_spec()
    assert spec.cpu_count >= 1
    assert spec.mem_total_bytes > 0
    assert spec.hostname
    assert isinstance(spec.os_name, platform.PlatformKind)

    limits = host_spec.capacity_limits(spec)
    assert 1 <= limits.max_workers <= 16
    assert limits.streaming_threshold_bytes == 50 * 1024 * 1024
    assert limits.control_plane_idle_budget_bytes == 128 * 1024 * 1024
    assert limits.control_plane_hard_cap_bytes == 512 * 1024 * 1024
    assert limits.ram_circuit_breaker_min_bytes == 2 * 1024 * 1024 * 1024

    # Synthetic low-RAM container HostSpec
    small_spec = host_spec.HostSpec(
        os_name=platform.PlatformKind.LINUX,
        arch="aarch64",
        cpu_count=2,
        mem_total_bytes=4 * 1024**3,
        mem_available_bytes=2 * 1024**3,
        is_container=True,
        is_wsl2=False,
        hostname="ascend-node",
        npu_arch="a3",
        phy_ids=host_spec.normalize_a3_dual_die_phy_ids(8),
    )
    small_limits = host_spec.capacity_limits(small_spec)
    assert small_limits.max_workers == 2
    assert small_limits.max_memory_bytes == 1024**3

    # A3 dual-Die phy_id normalization
    assert host_spec.normalize_a3_dual_die_phy_ids(0) == ()
    assert host_spec.normalize_a3_dual_die_phy_ids(1) == (0, 1)
    assert host_spec.normalize_a3_dual_die_phy_ids(8) == tuple(range(16))
    assert host_spec.normalize_a3_dual_die_phy_ids(2, dies_per_card=4) == (0, 1, 2, 3, 4, 5, 6, 7)

    with pytest.raises(ValueError):
        host_spec.normalize_a3_dual_die_phy_ids(-1)
    with pytest.raises(ValueError):
        host_spec.normalize_a3_dual_die_phy_ids(4, dies_per_card=0)
    with pytest.raises(ValueError):
        host_spec.normalize_a3_dual_die_phy_ids(True)  # type: ignore[arg-type]


# =============================================================================
# 7. core/runtime.py
# =============================================================================


@pytest.mark.tier1
def test_runtime_version_info_semver_and_monotonic_upgrade(tmp_path: Path) -> None:
    abi = runtime.platform_abi_key()
    assert abi.startswith(f"{platform.current_platform().value}-")
    assert abi.endswith(f"-py{sys.version_info.major}{sys.version_info.minor}")

    # Missing pointer -> clean defaults
    v_empty = runtime.runtime_version_info(data_home=tmp_path)
    assert v_empty.loaded_version == "0.2.0"
    assert v_empty.active_disk_version is None
    assert v_empty.restart_required is False
    assert v_empty.platform_abi_key == abi

    # Active disk version differs via canonical runtime/pointers.json -> restart_required=True
    rt_dir = tmp_path / "runtime"
    rt_dir.mkdir()
    (rt_dir / "pointers.json").write_text(
        json.dumps(
            {
                "schema": "mindie-runtime-pointers/1",
                "current": "darwin-arm64-py311-0.2.1-a1b2c3d4",
                "previous": "darwin-arm64-py311-0.2.0-00112233",
                "channel_revision": 2,
                "updated_at": "2026-12-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    v_ptr = runtime.runtime_version_info(data_home=tmp_path)
    assert v_ptr.active_disk_version == "0.2.1"
    assert v_ptr.active_slot_id == "darwin-arm64-py311-0.2.1-a1b2c3d4"
    assert v_ptr.previous_slot_id == "darwin-arm64-py311-0.2.0-00112233"
    assert v_ptr.restart_required is True
    (rt_dir / "pointers.json").unlink()

    legacy = json.dumps({"version": "0.2.1", "active_slot_id": "slot-2", "previous_slot_id": "slot-1"})
    for legacy_file in (rt_dir / "active.json", tmp_path / "active.json"):
        legacy_file.write_text(legacy, encoding="utf-8")
    inactive = runtime.runtime_version_info(data_home=tmp_path)
    assert inactive.active_slot_id is None and inactive.active_disk_version is None
    assert inactive.previous_slot_id is None and inactive.restart_required is False

    pointer_file = rt_dir / "pointers.json"
    pointer_file.write_text(legacy, encoding="utf-8")
    with pytest.raises(outcome.StateCorruptError, match="mindie-runtime-pointers/1") as corrupt:
        runtime.runtime_version_info(data_home=tmp_path)
    assert corrupt.value.path == pointer_file
    assert pointer_file.read_text(encoding="utf-8") == legacy

    # Forward-compatible SemVer matching & forbid exact pin (min==max / ==)
    assert runtime.check_version_specifier("1.5.0", ">=1.0.0,<2.0.0") is True
    assert runtime.check_version_specifier("2.0.0", ">=1.0.0,<2.0.0") is False
    assert runtime.check_version_specifier("1.2.9", "==1.2.*") is True
    assert runtime.check_version_specifier("1.3.0", "~=1.2") is True

    with pytest.raises(ValueError, match="forbidden"):
        runtime.check_version_specifier("1.2.3", "==1.2.3")
    with pytest.raises(ValueError, match="forbidden"):
        runtime.check_version_specifier("1.2.3", "===1.2.3")
    with pytest.raises(ValueError, match="min==max"):
        runtime.check_version_specifier("1.2.3", ">=1.2.3,<=1.2.3")
    with pytest.raises(ValueError, match="empty"):
        runtime.check_version_specifier("1.2.3", "   ")

    assert runtime.check_version_specifier("1.2.3", "==1.2.3", forbid_exact_pin=False) is True
    assert runtime.check_version_specifier("1.2.3", ">=1.2.3,<=1.2.3", forbid_exact_pin=False) is True

    # Monotonic upgrades
    assert runtime.is_monotonic_upgrade("0.2.0", 1, "0.2.1", 0) is True
    assert runtime.is_monotonic_upgrade("0.2.0", 1, "0.2.0", 2) is True
    assert runtime.is_monotonic_upgrade("0.2.0", 2, "0.2.0", 2) is False
    assert runtime.is_monotonic_upgrade("0.2.0", 2, "0.2.0", 1) is False
    assert runtime.is_monotonic_upgrade("0.2.1", 0, "0.2.0", 99) is False
    with pytest.raises(ValueError):
        runtime.is_monotonic_upgrade("0.2.0", -1, "0.2.1", 0)


# =============================================================================
# 8. core/observability.py
# =============================================================================


@pytest.mark.tier1
def test_observability_spans_and_diagnostic_sink() -> None:
    op1 = observability.generate_op_id()
    op2 = observability.generate_op_id()
    assert op1.startswith("op_") and op2.startswith("op_") and op1 != op2

    # Unregistered sink is zero-error no-op
    observability.register_diagnostic_sink(None)
    observability.emit_event("noop", op1, (("k", "v"),))

    events: list[tuple[str, str, tuple[tuple[str, str], ...]]] = []
    observability.register_diagnostic_sink(lambda kind, oid, flds: events.append((kind, oid, flds)))
    try:
        with (
            observability.start_span("outer") as outer_span,
            observability.start_span("inner") as inner_span,
        ):
            assert inner_span.parent_op_id == outer_span.op_id
        assert [e[0] for e in events] == ["span.start", "span.start", "span.end", "span.end"]
        assert dict(events[2][2])["outcome"] == "succeeded"

        events.clear()
        with pytest.raises(RuntimeError, match="boom"), observability.start_span("failing"):
            raise RuntimeError("boom")
        assert dict(events[-1][2])["outcome"] == "failed"
        assert dict(events[-1][2])["error_type"] == "RuntimeError"

        # Broken sink never crashes caller
        def _broken_sink(kind: str, oid: str, flds: tuple[tuple[str, str], ...]) -> None:
            raise ValueError("sink crashed")

        observability.register_diagnostic_sink(_broken_sink)
        observability.emit_event("test", op1)
    finally:
        observability.register_diagnostic_sink(None)


@pytest.mark.tier1
def test_observability_protocol_streams_physical_fd_isolation() -> None:
    child = r"""
import json
from mindie_agent.core.observability import protocol_streams

streams = protocol_streams()
print("stray library stdout noise", flush=True)
request = json.loads(streams.proto_in.readline())
protocol_streams().proto_out.write(json.dumps({"id": request["id"], "result": "clean"}) + "\n")
"""
    result = process.run_owned(process.ProcessSpec(
        (sys.executable, "-B", "-c", child),
        outcome.Deadline.from_timeout(5),
        cwd=REPO_ROOT,
        stdin_bytes=b'{"jsonrpc":"2.0","id":1}\n',
    ))
    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout) == {"id": 1, "result": "clean"}
    assert result.stderr.splitlines() == [b"stray library stdout noise"]


@pytest.mark.tier0
def test_observability_protocol_streams_non_fd_fallback() -> None:
    child = """
import io
import sys
from mindie_agent.core.observability import protocol_streams

output = sys.stdout
sys.stdin, sys.stdout, sys.stderr = io.StringIO("message"), io.StringIO(), io.StringIO()
streams = protocol_streams()
streams.proto_out.write(streams.proto_in.read().upper())
streams.diagnostic_err.write("diagnostic")
print(sys.stdout.getvalue(), sys.stderr.getvalue(), file=output)
"""
    result = process.run_owned(process.ProcessSpec(
        (sys.executable, "-B", "-c", child),
        outcome.Deadline.from_timeout(5),
        cwd=REPO_ROOT,
    ))
    assert result.exit_code == 0, result.stderr
    assert result.stdout.splitlines() == [b"MESSAGE diagnostic"]
    assert result.stderr == b""


# =============================================================================
# 9. AST Contract Verification: core/api.py Completeness & 8-Module Acyclic DAG
# =============================================================================


@pytest.mark.tier0
def test_core_api_ast_frozen_export_completeness() -> None:
    api_path = CORE_DIR / "api.py"
    source = api_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(api_path))

    # No try/except ImportError or fake stub definitions in core/api.py
    for node in tree.body:
        assert not isinstance(node, (ast.Try, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)), (
            f"core/api.py must be a pure re-export facade, found {type(node).__name__}"
        )

    imported_by_mod: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module != "__future__":
            prefix = "mindie_agent.core."
            assert node.module.startswith(prefix), f"Unexpected import in core/api.py: {node.module}"
            submod = node.module[len(prefix) :]
            imported_by_mod.setdefault(submod, set()).update(alias.name for alias in node.names)

    assert set(imported_by_mod.keys()) == set(FROZEN_API_EXPORTS.keys())
    for mod_name, expected_names in FROZEN_API_EXPORTS.items():
        assert imported_by_mod[mod_name] == expected_names, (
            f"core/api.py mismatch for core.{mod_name}: "
            f"missing={expected_names - imported_by_mod[mod_name]}, "
            f"extra={imported_by_mod[mod_name] - expected_names}"
        )

    # Verify __all__ matches exact union of all frozen symbols and excludes lazy Tier-2 modules
    all_values: set[str] | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    all_values = set(ast.literal_eval(node.value))
    expected_union = set().union(*FROZEN_API_EXPORTS.values())
    assert all_values == expected_union
    assert len(expected_union) == 144
    for forbidden_lazy in ("cli_kit", "net", "dfx_trace"):
        assert forbidden_lazy not in imported_by_mod


@pytest.mark.tier0
def test_t0_t1_acyclic_dag_lazy_packaging_and_frozen_slots() -> None:
    tier0_mods = {"outcome", "platform", "safetensors_header", "ascend_env"}
    tier1_allowed: dict[str, set[str]] = {
        "result": {"outcome", "platform"},
        "locks": {"outcome", "platform"},
        "host_spec": {"platform", "ascend_env"},
        "runtime": {"outcome", "platform"},
        "observability": {"outcome", "result"},
    }
    owned_mods = tier0_mods | set(tier1_allowed.keys())
    forbidden_top_imports = {"yaml", "torch", "torch_npu", "subprocess", "packaging"}

    edges: dict[str, set[str]] = {}
    for mod in sorted(owned_mods):
        mod_path = CORE_DIR / f"{mod}.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        deps: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".")[0]
                    assert root_pkg not in {"yaml", "torch", "torch_npu", "subprocess"}, (
                        f"Forbidden import {alias.name} in core/{mod}.py"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_pkg = node.module.split(".")[0]
                assert root_pkg not in {"yaml", "torch", "torch_npu", "subprocess"}, (
                    f"Forbidden import {node.module} in core/{mod}.py"
                )
                if node.module.startswith("mindie_agent."):
                    parts = node.module.split(".")
                    assert len(parts) >= 2 and parts[1] in {"core", "contracts"}, (
                        f"Upward import {node.module} in core/{mod}.py"
                    )
                    if parts[1] == "core" and len(parts) >= 3:
                        deps.add(parts[2])
        # Check no top-level packaging import (must be lazy inside functions)
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    assert alias.name.split(".")[0] not in forbidden_top_imports
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                assert stmt.module.split(".")[0] not in forbidden_top_imports

        if mod in tier0_mods:
            assert deps == set(), f"Tier-0 module core/{mod}.py must have 0 core deps, got {deps}"
        else:
            assert deps <= tier1_allowed[mod], (
                f"Tier-1 module core/{mod}.py deps {deps} exceed allowed {tier1_allowed[mod]}"
            )
        edges[mod] = deps

    # Verify graph is acyclic (Kahn's topological sort)
    indegree = {m: 0 for m in owned_mods}
    for m, deps in edges.items():
        for d in deps:
            if d in indegree:
                indegree[m] += 1
    queue = [m for m, deg in indegree.items() if deg == 0]
    visited = 0
    while queue:
        cur = queue.pop()
        visited += 1
        for m, deps in edges.items():
            if cur in deps:
                indegree[m] -= 1
                if indegree[m] == 0:
                    queue.append(m)
    assert visited == len(owned_mods)

    # Verify all exported dataclasses across the 8 T0/T1 modules are frozen + slots
    module_objs = {
        "outcome": outcome,
        "platform": platform,
        "safetensors_header": safetensors_header,
        "result": result,
        "locks": locks,
        "host_spec": host_spec,
        "runtime": runtime,
        "observability": observability,
    }
    dataclass_count = 0
    for mod_name, mod_obj in module_objs.items():
        for sym_name in FROZEN_API_EXPORTS[mod_name]:
            sym = getattr(mod_obj, sym_name)
            if dataclasses.is_dataclass(sym) and isinstance(sym, type):
                dataclass_count += 1
                assert sym.__dataclass_params__.frozen is True, f"{sym_name} must be frozen=True"
                assert "__slots__" in sym.__dict__, f"{sym_name} must use slots=True"
    assert dataclass_count == 17


@pytest.mark.tier1
def test_container_probe_distinguishes_absence_from_io_failure(tmp_path: Path) -> None:
    cgroup = tmp_path / "cgroup"
    cgroup.write_text("0::/init.scope\n", encoding="utf-8")
    marker = tmp_path / "containerenv"
    paths = {"proc_cgroup_path": cgroup, "container_markers": (marker,)}
    assert host_spec._detect_is_container(platform.PlatformKind.LINUX, **paths) is False

    cgroup.write_text("0::/kubepods/workload\n", encoding="utf-8")
    assert host_spec._detect_is_container(platform.PlatformKind.LINUX, **paths) is True

    cgroup.unlink()
    with pytest.raises(platform.PlatformProbeError) as missing:
        host_spec._detect_is_container(platform.PlatformKind.LINUX, **paths)
    assert missing.value.error_code == "CONTAINER_PROBE_UNAVAILABLE"
    assert isinstance(missing.value.__cause__, FileNotFoundError)

    marker.touch()
    assert host_spec._detect_is_container(platform.PlatformKind.LINUX, **paths) is True


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX ENOTDIR for a marker beneath a file")
def test_container_probe_preserves_marker_error_when_cgroup_is_not_containerized(
    tmp_path: Path,
) -> None:
    cgroup = tmp_path / "cgroup"
    cgroup.write_text("0::/init.scope\n", encoding="utf-8")
    broken_marker = tmp_path / "not-a-directory"
    broken_marker.touch()
    with pytest.raises(platform.PlatformProbeError) as unreadable:
        host_spec._detect_is_container(
            platform.PlatformKind.LINUX,
            container_markers=(broken_marker / "marker",),
            proc_cgroup_path=cgroup,
        )
    assert unreadable.value.error_code == "CONTAINER_PROBE_UNAVAILABLE"
    assert isinstance(unreadable.value.__cause__, NotADirectoryError)


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="Platform detection only checks for WSL on Linux")
@pytest.mark.parametrize("wsl_indicator", ["none", "interop", "version", "environment"])
def test_current_platform_uses_wsl_indicators(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wsl_indicator: str,
) -> None:
    monkeypatch.delenv("WSL_DISTRO_NAME", raising=False)
    interop = tmp_path / "WSLInterop"
    version = tmp_path / "version"
    version_text = "Linux version 6.8"
    if wsl_indicator == "interop":
        interop.touch()
    elif wsl_indicator == "version":
        version_text += "-microsoft-standard-WSL2"
    elif wsl_indicator == "environment":
        monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    version.write_text(version_text + "\n", encoding="ascii")

    expected = platform.PlatformKind.LINUX if wsl_indicator == "none" else platform.PlatformKind.WSL2
    assert platform.current_platform(interop_path=interop, proc_version_path=version) is expected


@pytest.mark.tier1
def test_host_inventory_does_not_treat_a_broken_device_directory_as_empty(tmp_path: Path) -> None:
    devices = tmp_path / "dev"
    devices.mkdir()
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 8000000 kB\nMemAvailable: 4000000 kB\n", encoding="ascii")
    cgroup = tmp_path / "cgroup"
    cgroup.write_text("0::/init.scope\n", encoding="ascii")
    inputs = {
        "platform_override": platform.PlatformKind.LINUX,
        "dev_dir": devices,
        "meminfo_path": meminfo,
        "cgroup_path": cgroup,
        "cgroup_root": tmp_path,
        "proc_cgroup_path": cgroup,
        "container_markers": (),
    }
    empty = host_spec.detect_host_spec(**inputs)
    assert empty.npu_arch == "none" and empty.phy_ids == ()

    devices.rmdir()
    devices.touch()
    with pytest.raises(platform.PlatformProbeError) as failed:
        host_spec.detect_host_spec(**inputs)
    assert failed.value.error_code == "NPU_DEVICE_PROBE_UNAVAILABLE"
    assert isinstance(failed.value.__cause__, OSError)


@pytest.mark.tier1
def test_host_inventory_preserves_hostname_lookup_error(tmp_path: Path) -> None:
    hostname = tmp_path / "hostname"

    def read_hostname() -> str:
        return hostname.read_text(encoding="utf-8")

    with pytest.raises(platform.PlatformProbeError) as failed:
        host_spec.detect_host_spec(hostname_fn=read_hostname)
    assert failed.value.error_code == "HOST_IDENTITY_UNAVAILABLE"
    cause = failed.value.__cause__
    assert isinstance(cause, FileNotFoundError)
    assert cause.filename == str(hostname)


@pytest.mark.tier1
def test_local_ram_admission_distinguishes_unavailable_telemetry_from_zero(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    cgroup = tmp_path / "cgroup"
    cgroup.write_text("0::/init.scope\n", encoding="ascii")
    inputs = {
        "platform_override": platform.PlatformKind.LINUX,
        "meminfo_path": meminfo,
        "cgroup_path": cgroup,
        "cgroup_root": tmp_path,
    }
    physical = "MemTotal: 8000000 kB\nMemAvailable: 4000000 kB\n"
    with pytest.raises(platform.PlatformProbeError) as no_meminfo:
        platform.check_local_ram_circuit_breaker(**inputs)
    assert no_meminfo.value.error_code == "PHYSICAL_MEMORY_PROBE_UNAVAILABLE"
    assert isinstance(no_meminfo.value.__cause__, FileNotFoundError)

    meminfo.write_text(physical + "SwapTotal: 0 kB\n", encoding="ascii")
    with pytest.raises(platform.PlatformProbeError, match="SwapFree") as no_swap:
        platform.check_local_ram_circuit_breaker(**inputs)
    assert no_swap.value.error_code == "SWAP_PROBE_UNAVAILABLE"

    meminfo.write_text(physical + "SwapTotal: 0 kB\nSwapFree: 0 kB\n", encoding="ascii")
    measured = platform.check_local_ram_circuit_breaker(**inputs)
    assert measured.ok and measured.swap_total_bytes == 0
    too_small = platform.check_local_ram_circuit_breaker(min_available_bytes=8 * 1024**3, **inputs)
    assert not too_small.ok and too_small.available_bytes == 4000000 * 1024


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "darwin", reason="Probe a missing Darwin system library")
def test_darwin_memory_and_swap_loader_errors_are_unavailable() -> None:
    with pytest.raises(platform.PlatformProbeError) as physical:
        platform._read_memory_bytes(platform.PlatformKind.DARWIN)
    assert physical.value.error_code == "PHYSICAL_MEMORY_PROBE_UNAVAILABLE"
    assert isinstance(physical.value.__cause__, OSError)

    with pytest.raises(platform.PlatformProbeError) as swap:
        platform.read_local_swap_usage(platform.PlatformKind.DARWIN)
    assert swap.value.error_code == "SWAP_PROBE_UNAVAILABLE"
    assert isinstance(swap.value.__cause__, OSError)


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="Probe an unavailable Windows system API")
def test_windows_memory_and_commit_api_errors_are_unavailable() -> None:
    with pytest.raises(platform.PlatformProbeError) as physical:
        platform._read_memory_bytes(platform.PlatformKind.WIN32)
    assert physical.value.error_code == "PHYSICAL_MEMORY_PROBE_UNAVAILABLE"
    assert isinstance(physical.value.__cause__, AttributeError)

    with pytest.raises(platform.PlatformProbeError) as commit:
        platform.read_local_swap_usage(platform.PlatformKind.WIN32)
    assert commit.value.error_code == "COMMIT_CHARGE_PROBE_UNAVAILABLE"
    assert isinstance(commit.value.__cause__, AttributeError)
