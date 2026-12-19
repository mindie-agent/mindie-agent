# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier 0/1/2 tests for CANN 9.x native steady-state profiling capture.

[Role]
  Validate CANN backend selection, /dev/shm control plane, Principle-10
  timeout arithmetic, Level-3 transient contamination audit, CLI contract, and
  live Ascend 950DT (CANN 9.2.1) Gear-1/Gear-2/Attach hardware execution.

[Invariants]
  * Isolates HOME, MINDIE_CONFIG_HOME, MINDIE_DATA_HOME, MINDIE_DIAGNOSTICS_ROOT,
    and MINDIE_CAPTURE_SHM_DIR in every test (Principle 16).
  * Live NPU tests check ``npu-smi info`` first and never disturb foreign PIDs
    (Guardrail P6.3).

[Timeouts & Locks]
  Tier 0 < 5s, Tier 1 < 15s, Tier 2 live NPU < 60s bounded SSH/process runs.

[Side-Effect Policy]
  All local artifacts stay under pytest ``tmp_path``; remote live tests use
  trap-cleaned ``/tmp/mindie-cann9-cap-*`` directories.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler import ProfilerUsageError
from mindie_agent.profiler import (
    __main__ as cli_root,
)
from mindie_agent.profiler.capture import cann_abi, lease_receipt
from mindie_agent.profiler.capture.cann_abi import (
    build_cann_runtime_env,
    discover_cann9,
    parse_cann_install_info,
    parse_cann_version_tuple,
)
from mindie_agent.profiler.capture.native_capture import (
    CAPTURE_SCHEMA,
    _aggregate_gear1_worker_payload,
    _export_and_analyze_gear2,
    audit_worker_steady_state,
    capture_profile,
    validate_capture_timeouts,
)
from mindie_agent.profiler.capture.native_capture_shm import (
    GEAR_FAST_MSPTI,
    MODE_COORDINATED,
    PHASE_ARMED,
    PHASE_START_NOW,
    WORKER_DONE,
    WORKER_GATE_READY,
    CaptureShmSession,
    PipeTailDrainer,
    mark_capture_step,
    resolve_shm_backing_path,
)
from mindie_agent.profiler.cli.capture import build_capture_command, build_capture_parser

_REAL_SSH_HOME = str(Path.home())


def _ssh_client_env() -> dict[str, str]:
    env = dict(os.environ)
    env["HOME"] = _REAL_SSH_HOME
    return env


@pytest.fixture(autouse=True)
def _isolated_mindie_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "isolated_home"
    cfg = tmp_path / "isolated_config"
    data = tmp_path / "isolated_data"
    diag = tmp_path / "isolated_diag"
    shm = tmp_path / "isolated_shm"
    for p in (home, cfg, data, diag, shm):
        p.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(cfg))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data))
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(diag))
    monkeypatch.setenv("MINDIE_CAPTURE_SHM_DIR", str(shm))


def _create_synthetic_cann_tree(
    root: Path,
    *,
    version: str = "9.2.1",
    arch: str = "aarch64",
    include_shape_macro: bool = True,
) -> Path:
    arch_dir = root / f"{arch}-linux"
    (arch_dir / "include" / "acl").mkdir(parents=True, exist_ok=True)
    (arch_dir / "lib64").mkdir(parents=True, exist_ok=True)
    (arch_dir / "bin").mkdir(parents=True, exist_ok=True)
    (root / "tools" / "mspti" / "include").mkdir(parents=True, exist_ok=True)
    (root / "tools" / "mspti" / "lib64").mkdir(parents=True, exist_ok=True)
    (root / "tools" / "profiler" / "bin").mkdir(parents=True, exist_ok=True)
    (root / "tools" / "profiler" / "lib64").mkdir(parents=True, exist_ok=True)

    (arch_dir / "ascend_toolkit_install.info").write_text(
        f"package_name=cann-toolkit\nversion={version}\n"
        f"innerversion=V100R001C12SPC002B201\narch={arch}\n",
        encoding="utf-8",
    )
    acl_rt_body = "aclError aclrtApiInjectionSetFunc(const char* name, aclrtApiFunc func);\n"
    acl_prof_body = (
        "#define ACL_PROF_AICORE_SHAPE 0x800000000ULL\n"
        if include_shape_macro
        else "/* missing shape */\n"
    )
    (arch_dir / "include" / "acl" / "acl_rt.h").write_text(acl_rt_body, encoding="utf-8")
    (arch_dir / "include" / "acl" / "acl_prof.h").write_text(acl_prof_body, encoding="utf-8")
    (root / "tools" / "mspti" / "include" / "mspti.h").write_text("/* mspti */\n", encoding="utf-8")
    for lib_rel in (
        arch_dir / "lib64" / "libascendcl.so",
        arch_dir / "lib64" / "libmsprofiler.so",
        root / "tools" / "mspti" / "lib64" / "libmspti.so",
    ):
        lib_rel.write_bytes(b"\x7fELF-stub")
    msprof = root / "tools" / "profiler" / "bin" / "msprof"
    msprof.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    msprof.chmod(0o755)
    return root


def _write_tool(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_capture_headers(inc: Path, mspti_include: Path) -> None:
    (inc / "acl").mkdir(parents=True, exist_ok=True)
    mspti_include.mkdir(parents=True, exist_ok=True)
    (inc / "acl" / "acl_rt.h").write_text(
        "#ifndef TEST_ACL_RT_H\n#define TEST_ACL_RT_H\n#include <stddef.h>\n#include <stdint.h>\n"
        "typedef int aclError;\ntypedef void *aclrtStream;\ntypedef void *aclrtEvent;\ntypedef void *aclrtApiFunc;\n"
        "typedef void *aclmdlRI;\ntypedef int aclmdlRICaptureMode;\ntypedef int aclrtMemMallocPolicy;\n"
        "aclError aclrtSynchronizeDevice(void);\n"
        "aclError aclrtSynchronizeStreamWithTimeout(aclrtStream stream, int32_t timeout);\n"
        "aclError aclrtSynchronizeDeviceWithTimeout(int32_t timeout);\n"
        "aclError aclrtSynchronizeEvent(aclrtEvent event);\n"
        "aclError aclrtSynchronizeEventWithTimeout(aclrtEvent event, int32_t timeout);\n"
        "aclError aclrtStreamWaitEvent(aclrtStream stream, aclrtEvent event);\n"
        "aclError aclrtApiInjectionGetFunc(const char *n, aclrtApiFunc *o, aclrtApiFunc *c);\n"
        "aclError aclrtApiInjectionSetFunc(const char *n, aclrtApiFunc f);\n#endif\n",
        encoding="utf-8",
    )
    (inc / "acl" / "acl_prof.h").write_text(
        "#ifndef TEST_ACL_PROF_H\n#define TEST_ACL_PROF_H\n#include <stddef.h>\n#include <stdint.h>\n"
        "typedef struct aclprofConfig aclprofConfig;\ntypedef int aclprofAicoreMetrics;\n"
        "typedef void aclprofAicoreEvents;\n"
        "#define ACL_PROF_ACL_API 1ULL\n#define ACL_PROF_TASK_TIME 2ULL\n"
        "#define ACL_PROF_AICORE_METRICS 4ULL\n#define ACL_PROF_AICPU 8ULL\n"
        "#define ACL_PROF_HCCL_TRACE 16ULL\n#define ACL_PROF_MSPROFTX 32ULL\n"
        "#define ACL_PROF_RUNTIME_API 64ULL\n#define ACL_PROF_OP_ATTR 128ULL\n"
        "#define ACL_PROF_AICORE_SHAPE 256ULL\n#endif\n",
        encoding="utf-8",
    )
    (mspti_include / "mspti.h").write_text(
        "#ifndef TEST_MSPTI_H\n#define TEST_MSPTI_H\n#include <stddef.h>\n#include <stdint.h>\n"
        "typedef int msptiResult;\n#define MSPTI_SUCCESS 0\ntypedef void *msptiSubscriberHandle;\n"
        "typedef int msptiCallbackDomain;\ntypedef int msptiCallbackId;\ntypedef void msptiCallbackData;\n"
        "typedef void (*msptiCallbackFunc)(void *, msptiCallbackDomain, msptiCallbackId, const msptiCallbackData *);\n"
        "typedef void (*msptiBuffersCallbackRequestFunc)(uint8_t **, size_t *, size_t *);\n"
        "typedef void (*msptiBuffersCallbackCompleteFunc)(uint8_t *, size_t, size_t);\n"
        "typedef enum { MSPTI_ACTIVITY_KIND_KERNEL = 1, MSPTI_ACTIVITY_KIND_HCCL = 2, "
        "MSPTI_ACTIVITY_KIND_COMMUNICATION = 3 } msptiActivityKind;\n"
        "typedef struct { msptiActivityKind kind; } msptiActivity;\n"
        "typedef struct { msptiActivityKind kind; uint64_t start; uint64_t end; struct { uint32_t streamId; } ds; "
        "const char *type; const char *name; } msptiActivityKernel;\n"
        "typedef struct { msptiActivityKind kind; uint64_t start; uint64_t end; struct { uint32_t streamId; } ds; "
        "double bandWidth; const char *name; const char *commName; } msptiActivityHccl;\n"
        "typedef struct { msptiActivityKind kind; uint64_t start; uint64_t end; struct { uint32_t streamId; } ds; "
        "uint64_t count; const char *algType; const char *name; const char *commName; } msptiActivityCommunication;\n"
        "#endif\n",
        encoding="utf-8",
    )


def _compile_shared_library(tmp_path: Path, target: Path, source: str) -> None:
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        pytest.skip("a C compiler is required for the ELF fixture")
    src = tmp_path / f"{target.stem}.c"
    src.write_text(source, encoding="utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    result = run_owned(ProcessSpec(
        argv=(compiler, "-shared", "-fPIC", "-o", str(target), str(src)),
        deadline=Deadline.from_timeout(10),
    ))
    assert result.exit_code == 0, result.stderr.decode()


_ACL_EXPORTS = ("aclrtApiInjectionSetFunc", "aclrtApiInjectionGetFunc")
_MSPTI_EXPORTS = (
    "msptiSubscribe", "msptiUnsubscribe", "msptiActivityRegisterCallbacks",
    "msptiActivityEnable", "msptiActivityDisable", "msptiActivityGetNextRecord",
    "msptiActivityFlushAll", "msptiGetTimestamp",
)
_ACLPROF_EXPORTS = (
    "aclprofInit", "aclprofFinalize", "aclprofCreateConfig",
    "aclprofDestroyConfig", "aclprofStart", "aclprofStop",
)


def _elf_exports(
    tmp_path: Path, target: Path, symbols: tuple[str, ...], *, constructor: str = "",
) -> None:
    # The native probe resolves ELF symbols. Capture workers in these CPU tests
    # communicate through SHM and never invoke these vendor entry points.
    exports = "".join(f"int {name}(void) {{ return 1; }}\n" for name in symbols)
    _compile_shared_library(tmp_path, target, constructor + exports)


def _create_cpu_cann_tree(tmp_path: Path) -> Path:
    root = _create_synthetic_cann_tree(tmp_path / "cann")
    install = discover_cann9(root)
    _write_capture_headers(install.acl_include_dir, install.mspti_include_dir)
    _elf_exports(tmp_path, install.libascendcl_so, _ACL_EXPORTS)
    _elf_exports(tmp_path, install.libmspti_so, _MSPTI_EXPORTS)
    return root


def _cpu_capture_lease(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int = 1) -> dict:
    """Provide local die observations and the active lease required by capture."""
    dies = list(range(workers))
    info = (
        "| NPU Name | Health | Power(W) Temp(C) |\n"
        "| Chip | Bus-Id | Aicore(%) HBM-Usage(MB) |\n"
        "+==============================+\n"
        + "".join(
            f"| {die} Ascend950DT | OK | 20.0 40 |\n"
            f"| 0 {die} | 0000:01:00.0 | 0 0 / 98304 |\n"
            for die in dies
        )
        + "+==============================+\n"
        + "".join(f"No running processes found in NPU {die}\n" for die in dies)
    )
    smi = _write_tool(tmp_path / "bin" / "npu-smi", f"""import sys
if sys.argv[1:] != ["info"]:
    sys.exit("unsupported npu-smi arguments")
print({info!r}, end="")
""")
    monkeypatch.setenv("PATH", str(smi.parent), prepend=os.pathsep)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", ",".join(map(str, dies)))
    monkeypatch.setenv("MINDIE_LEASE_OWNER", "cpu-test")
    return lease_receipt.parse_lease_receipt({
        "schema_version": lease_receipt.LEASE_RECEIPT_SCHEMA,
        "lease_id": "cpu-capture", "fence_token": 1, "coordination_epoch": 1,
        "state": "active", "owner": "cpu-test", "resources_released": False,
        "receipt_unconfirmed": False, "allowed_phy_ids": dies,
        "ascend_rt_visible_devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "expires_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
    })


def _write_capture_msprof(path: Path, calls: Path) -> Path:
    """Expose a command-line exporter with a workload and a separate CSV export."""
    csv = ("Op Name,Op Type,Task Type,Task Start Time(us),Task Duration(us)\n"
           "MatMul_0,MatMul,AI_CORE,100.0,20.0\n")
    return _write_tool(path, f"""import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

with Path({str(calls)!r}).open("a") as log:
    log.write(json.dumps([time.monotonic(), sys.argv]) + "\\n")
args = dict(arg.split("=", 1) for arg in sys.argv[1:])
root = Path(args["--output"])
if "--application" in args:
    sys.exit(subprocess.run(shlex.split(args["--application"]), check=False).returncode)
if args["--export"] != "on":
    sys.exit("expected --export=on")
output = root / "PROF_0" / "mindstudio_profiler_output"
output.mkdir(parents=True)
(output / "op_summary_1.csv").write_text({csv!r})
""")


@pytest.mark.skipif(sys.platform != "linux", reason="Native CANN discovery requires Linux")
@pytest.mark.parametrize("version", ["8.2.RC1", "9.0.0", "9.1.0"])
def test_older_cann_uses_msprof_without_probing_native(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str,
) -> None:
    root = _create_synthetic_cann_tree(tmp_path / "cann", version=version)
    install = discover_cann9(root, host_machine="aarch64")
    assert (install.major_version, install.minor_version) == parse_cann_version_tuple(version)[:2]

    calls = tmp_path / "msprof.jsonl"
    _write_capture_msprof(install.msprof_bin, calls)
    lease = _cpu_capture_lease(tmp_path, monkeypatch)
    cap = cann_abi.capability_matrix(install)
    assert cap["probe_reason"] == "CANN version is below 9.2"
    assert cap["probe_exit_code"] is None
    assert cap["native_shim"] is False
    assert cap["msprof"] == str(install.msprof_bin)

    workload = tmp_path / "test workload.py"
    receipt = tmp_path / "workload.ran"
    workload.write_text(f"from pathlib import Path\nPath({str(receipt)!r}).write_text('ran')\n")
    started = time.monotonic()
    report = capture_profile(
        command=[sys.executable, str(workload)],
        cann_root=root,
        output_dir=tmp_path / "capture",
        gear="fast",
        warmup_timeout_s=1.0,
        capture_timeout_s=1.0,
        export_timeout_s=3.0,
        cleanup_grace_s=0.1,
        outer_timeout_s=5.1,
        lease_overlay=lease,
    )
    assert report["status"] == "completed", report
    assert report["backend"] == "msprof"
    assert report["capture_tier"] == "l1"
    assert report["schema_version"] == CAPTURE_SCHEMA
    invocations = [json.loads(line) for line in calls.read_text().splitlines()]
    assert [argv[0] for _, argv in invocations] == [str(install.msprof_bin)] * 2
    assert f"--application={sys.executable} '{workload}'" in invocations[0][1]
    assert "--export=on" in invocations[1][1]
    assert started <= invocations[0][0] < started + 2.0
    assert receipt.read_text() == "ran"


@pytest.mark.skipif(sys.platform != "linux", reason="Native CANN discovery requires Linux")
def test_offline_export_resolves_toolkit_before_driver_stubs(tmp_path: Path) -> None:
    install = discover_cann9(_create_synthetic_cann_tree(tmp_path / "cann"), host_machine="aarch64")
    with pytest.raises(ProfilerUsageError, match="--cpu-only"):
        build_cann_runtime_env(install, cpu_only=True)
    devlib = install.arch_dir / "devlib"
    devlib.mkdir()
    (devlib / "libascend_hal.so").touch()
    driver = tmp_path / "driver" / "lib64"
    driver.mkdir(parents=True)
    (driver / "libascend_hal.so").touch()
    base = {"LD_LIBRARY_PATH": str(driver)}
    offline = build_cann_runtime_env(install, base, cpu_only=True, driver_root=driver.parent)
    libs = offline["LD_LIBRARY_PATH"].split(os.pathsep)
    assert libs.index(str(install.arch_dir / "lib64")) < libs.index(str(devlib)) < libs.index(str(driver))
    assert str(devlib) not in build_cann_runtime_env(install, base, driver_root=driver.parent)["LD_LIBRARY_PATH"]


@pytest.mark.skipif(sys.platform != "linux", reason="Native CANN discovery requires Linux")
def test_cann92_native_capability_requires_runtime_symbols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cann9_dir = _create_synthetic_cann_tree(tmp_path / "cann-9.2.1", version="9.2.1")
    install = discover_cann9(cann9_dir, host_machine="aarch64")
    assert install.major_version == 9
    assert install.minor_version == 2
    assert install.version == "9.2.1"
    assert parse_cann_version_tuple(install.version) == (9, 2, "1")
    assert cann_abi.capability_matrix(install)["native_shim"] is False

    _elf_exports(tmp_path, install.libascendcl_so, _ACL_EXPORTS[:1])
    lacking_getter = cann_abi.capability_matrix(install)
    assert lacking_getter["native_shim"] is False
    assert "aclrtApiInjectionGetFunc" in lacking_getter["probe_stderr"]
    _elf_exports(tmp_path, install.libascendcl_so, _ACL_EXPORTS[1:])
    lacking_setter = cann_abi.capability_matrix(install)
    assert lacking_setter["native_shim"] is False
    assert "aclrtApiInjectionSetFunc" in lacking_setter["probe_stderr"]
    _elf_exports(tmp_path, install.libascendcl_so, _ACL_EXPORTS)
    _elf_exports(tmp_path, install.libmspti_so, _MSPTI_EXPORTS)
    _elf_exports(tmp_path, install.libmsprofiler_so, _ACLPROF_EXPORTS)
    assert cann_abi.capability_matrix(install, gear="l0")["native_shim"] is True
    assert cann_abi.capability_matrix(install, gear="deep")["native_shim"] is True
    shape_header = install.acl_include_dir / "acl" / "acl_prof.h"
    shape_header.write_text("/* no shape macro */\n", encoding="utf-8")
    assert cann_abi.capability_matrix(install, gear="deep")["native_shim"] is False
    assert cann_abi.capability_matrix(install, gear="fast")["native_shim"] is True

    info = parse_cann_install_info("version=9.2.1\ninnerversion=V100\n")
    assert info["version"] == "9.2.1"
    env = build_cann_runtime_env(install, base_env={"LD_LIBRARY_PATH": "/custom/lib"})
    ld_parts = env["LD_LIBRARY_PATH"].split(os.pathsep)
    assert str(install.cann_root / "tools" / "profiler" / "lib64") in ld_parts
    assert ld_parts[-1] == "/custom/lib"

    monkeypatch.setenv("LD_PRELOAD", "/absent/test-preload.so")
    fast = cann_abi.capability_matrix(install, gear="l0")
    assert fast["native_shim"] is True
    assert fast["probe_stderr"] == ""


def test_timeout_arithmetic_enforces_principle_10() -> None:
    resolved = validate_capture_timeouts(
        gear="deep",
        warmup_timeout_s=30.0,
        capture_timeout_s=20.0,
        export_timeout_s=40.0,
        cleanup_grace_s=10.0,
        outer_timeout_s=None,
    )
    assert resolved == (100.0, 40.0)

    with pytest.raises(ProfilerUsageError, match="Principle 10"):
        validate_capture_timeouts(
            gear="deep",
            warmup_timeout_s=30.0,
            capture_timeout_s=20.0,
            export_timeout_s=40.0,
            cleanup_grace_s=10.0,
            outer_timeout_s=95.0,
        )


@pytest.mark.parametrize(("gear", "expected_budget"), [
    ("l0", (60.0, 0.0)), ("l1", (60.0, 0.0)), ("fast", (60.0, 0.0)),
    ("l2", (100.0, 40.0)), ("deep", (100.0, 40.0)),
])
def test_native_capture_cli_gears_and_attach_flags(gear, expected_budget, tmp_path: Path) -> None:
    plan = build_capture_command(
        "cann9_mspti_fast",
        output_dir=tmp_path,
        native_cann9_options={"gear": gear, "attach_session_id": "standby", "target_capture_steps": 7},
    )
    args = build_capture_parser().parse_args(plan["argv"][4:])
    assert plan["argv"][plan["argv"].index("--steps") + 1] == "7"
    assert plan["argv"][-2:] == ["--attach", "standby"]
    assert (args.gear, args.target_capture_steps, args.attach_session_id) == (gear, 7, "standby")
    assert validate_capture_timeouts(
        gear=args.gear, warmup_timeout_s=30.0, capture_timeout_s=20.0,
        export_timeout_s=40.0, cleanup_grace_s=10.0, outer_timeout_s=None,
    ) == expected_budget


def test_l3_steady_audit_detects_rampup_and_graph_contamination() -> None:
    # Clean 5 steps, each 2000 us (2,000,000 ns) -> sum_ns = 10_000_000, sum_sq_us = 5 * 4_000_000 = 20_000_000
    clean_worker = {
        "captured_steps": 5,
        "graph_captures_in_window": 0,
        "allocs_in_window": 0,
        "mspti_records_dropped": 0,
        "window_capture_sum_step_ns": 10_000_000,
        "window_capture_sum_sq_us": 20_000_000,
    }
    clean_audit = audit_worker_steady_state(
        clean_worker,
        target_capture_steps=5,
        max_cv_ppm=100_000,
        require_zero_alloc_steps=True,
    )
    assert clean_audit["transient_contaminated"] is False
    assert clean_audit["complete_window"] is True
    assert clean_audit["captured_step_cv_ppm"] == 0
    assert clean_audit["audit_flags"] == []

    # Ramp-up spike inside capture window: [10000 us, 2000 us, 2000 us, 2000 us, 2000 us]
    # sum = 18_000_000 ns, sum_sq_us = 100_000_000 + 4 * 4_000_000 = 116_000_000
    spiky_worker = {
        "captured_steps": 5,
        "graph_captures_in_window": 1,
        "allocs_in_window": 2,
        "mspti_records_dropped": 0,
        "window_capture_sum_step_ns": 18_000_000,
        "window_capture_sum_sq_us": 116_000_000,
    }
    spiky_audit = audit_worker_steady_state(
        spiky_worker,
        target_capture_steps=5,
        max_cv_ppm=100_000,
        require_zero_alloc_steps=True,
    )
    assert spiky_audit["transient_contaminated"] is True
    flags = " ".join(spiky_audit["audit_flags"])
    assert "graph_capture_during_window:1" in flags
    assert "hbm_malloc_churn_during_window:2" in flags
    assert "captured_step_cv_spike:" in flags


def test_gear1_payload_aggregation_classifies_blocks_without_double_counting_comm() -> None:
    raw = {
        "observed_event_span_ns": 10_000_000,
        "device_busy_union_ns": 8_500_000,
        "exposed_comm_ns": 1_500_000,
        "device_uncovered_ns": 1_500_000,
        "interval_count": 30,
        "interval_overflow": False,
        "operators": [
            {
                "kind": "kernel",
                "op_type": "KERNEL_MIX_AIV",
                "name": "FlashAttentionScore",
                "comm_name": "",
                "count": 10,
                "total_ns": 4_000_000,
                "min_ns": 390_000,
                "max_ns": 410_000,
                "bw_gbps_mean": 0.0,
            },
            {
                "kind": "kernel",
                "op_type": "KERNEL_AICORE",
                "name": "GroupedMatmulV4",
                "comm_name": "",
                "count": 10,
                "total_ns": 3_000_000,
                "min_ns": 295_000,
                "max_ns": 305_000,
                "bw_gbps_mean": 0.0,
            },
            {
                "kind": "hccl",
                "op_type": "HCCL",
                "name": "hcom_allReduce__901",
                "comm_name": "tp_group",
                "count": 10,
                "total_ns": 2_000_000,
                "min_ns": 190_000,
                "max_ns": 210_000,
                "bw_gbps_mean": 142.5,
            },
            {
                "kind": "comm",
                "op_type": "MESH",
                "name": "hcom_allReduce__logical",
                "comm_name": "tp_group",
                "count": 10,
                "total_ns": 2_050_000,
                "min_ns": 200_000,
                "max_ns": 215_000,
                "bw_gbps_mean": 0.0,
            },
        ],
    }
    agg = _aggregate_gear1_worker_payload(raw, top_n=8)
    # Activity sum counts physical kernel + hccl (4 + 3 + 2 = 9 ms), NOT logical comm wrapper
    assert agg["device_activity_sum_ms"] == 9.0
    assert agg["device_busy_union_ms"] == 8.5
    assert agg["exposed_comm_ms"] == 1.5
    assert agg["underfeed_bubble_ratio"] == 0.15
    assert agg["block_activity_ms"]["Attention"] == 4.0
    assert agg["block_activity_ms"]["MoE"] == 3.0
    assert agg["block_activity_ms"]["Comm"] == 2.0


def test_shm_control_plane_roundtrip_and_cli_contract(tmp_path: Path) -> None:
    assert mark_capture_step() is False

    shm_path = resolve_shm_backing_path("unit_sess_01", shm_dir=tmp_path)
    out_dir = tmp_path / "cap_out"
    out_dir.mkdir()
    with CaptureShmSession(shm_path, create=True, unlink_on_close=False) as writer:
        gen = writer.configure_run(
            session_id="unit_sess_01",
            output_dir=out_dir,
            gear=GEAR_FAST_MSPTI,
            control_mode=MODE_COORDINATED,
            desired_phase=PHASE_ARMED,
            min_warmup_steps=3,
            steady_window_steps=4,
            target_capture_steps=6,
            max_cv_ppm=120_000,
        )
        assert gen == 1
        # Simulate one NPU worker claiming slot 0
        slot0 = writer.view.slots[0]
        slot0.pid = 4242
        slot0.logical_device_id = 0
        slot0.physical_device_id = 3
        slot0.acked_generation = 1
        slot0.worker_state = WORKER_GATE_READY
        slot0.total_steps = 7
        slot0.claimed = 2

        with CaptureShmSession(shm_path, create=False, unlink_on_close=False) as reader:
            snap = reader.snapshot_workers(generation=1)
            assert len(snap) == 1
            assert reader.snapshot_workers(generation=2) == []
            assert snap[0]["pid"] == 4242
            assert snap[0]["physical_device_id"] == 3
            assert snap[0]["worker_state"] == "gate_ready"
            reader.set_phase(PHASE_START_NOW)
            assert writer.view.header.desired_phase == PHASE_START_NOW

        slot0.worker_state = WORKER_DONE
        slot0.captured_steps = 6
        slot0.summary_written = 1
        del slot0

    shm_path.unlink(missing_ok=True)
    with pytest.raises(SystemExit) as excinfo:
        cli_root.main(["capture", "--help"])
    assert excinfo.value.code == 0
    assert cli_root.main(["capture"]) == 2


@pytest.mark.skipif(sys.platform != "linux", reason="Native CANN capture requires Linux")
def test_pipe_drainer_incomplete_window_and_shared_export_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    # 1. PipeTailDrainer drains multi-MiB child stdout/stderr without blocking pipes
    chatty = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; chunk = 'X' * 65536 + '\\n';\n"
            "for _ in range(48): sys.stdout.write(chunk); sys.stderr.write(chunk)\n"
            "sys.stderr.write('TAIL_MARKER_OK\\n')",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    drainer = PipeTailDrainer(chatty.stdout, chatty.stderr, max_bytes=2048)
    assert chatty.wait(timeout=5.0) == 0
    out_tail, err_tail = drainer.finish(timeout_s=1.0)
    assert len(out_tail) <= 2048
    assert "TAIL_MARKER_OK" in err_tail

    # 2. Shared export deadline stops immediately without a 5s floor when budget expires
    cann_dir = _create_synthetic_cann_tree(tmp_path / "cann_exp", version="9.2.1")
    install = discover_cann9(cann_dir, host_machine="aarch64")
    w_dirs: list[Path] = []
    for idx in range(3):
        wd = tmp_path / "gen_1" / f"rank_{idx}"
        (wd / f"PROF_{idx}").mkdir(parents=True)
        w_dirs.append(wd)
    slow_msprof = tmp_path / "slow_msprof.py"
    slow_msprof.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(0.4)\n", encoding="utf-8")
    slow_msprof.chmod(0o755)
    install_slow = replace(install, msprof_bin=slow_msprof)
    t0 = time.monotonic()
    _, c7_rep, exp_errs = _export_and_analyze_gear2(
        install_slow,
        w_dirs,
        gen_out_dir=tmp_path / "gen_1",
        export_deadline=t0 + 0.15,
        export_timeout_s=0.15,
        top_n=5,
    )
    elapsed = time.monotonic() - t0
    assert c7_rep is None
    assert elapsed < 1.5
    assert any("msprof_export_timeout_exceeded" in e for e in exp_errs)

    # 3. Incomplete capture window (< target_capture_steps) fails capture_profile honestly
    cann_root = _create_cpu_cann_tree(tmp_path)
    lease = _cpu_capture_lease(tmp_path, monkeypatch)
    shm_p = resolve_shm_backing_path("short_win_sess", shm_dir=tmp_path)
    with CaptureShmSession(shm_p, create=True, unlink_on_close=False) as s:
        s.configure_run(
            session_id="short_win_sess",
            output_dir=tmp_path / "out_short",
            gear=GEAR_FAST_MSPTI,
            control_mode=MODE_COORDINATED,
            desired_phase=PHASE_ARMED,
            min_warmup_steps=1,
            steady_window_steps=1,
            target_capture_steps=6,
            max_cv_ppm=100_000,
            bump_generation=False,
        )
        # Pre-populate a worker that acknowledges gen 1 and exits early with only 2/6 steps
        w_json = tmp_path / "out_short" / "gen_1" / "worker.json"
        w_json.parent.mkdir(parents=True, exist_ok=True)
        w_json.write_text(json.dumps({"operators": []}), encoding="utf-8")
        sl = s.view.slots[0]
        sl.pid = 9999
        sl.acked_generation = 1
        sl.captured_steps = 2
        sl.summary_written = 1
        sl.worker_state = WORKER_DONE
        sl.artifact_path = str(w_json).encode("utf-8")
        sl.claimed = 2
        del sl

    rep = capture_profile(
        attach_session_id="short_win_sess",
        cann_root=cann_root,
        lease_overlay=lease,
        shm_dir=tmp_path,
        output_dir=tmp_path / "out_short",
        gear="fast",
        target_capture_steps=6,
        warmup_timeout_s=1.0,
        capture_timeout_s=1.0,
        cleanup_grace_s=0.2,
    )
    assert rep["status"] == "failed"
    assert any("incomplete_capture_window:slot_0:2/6" in n for n in rep["notes"])
    shm_p.unlink(missing_ok=True)


def _probe_live_cann9_host() -> str | None:
    host = os.environ.get("MINDIE_LIVE_CANN9_HOST", "").strip()
    if not host:
        return None
    try:
        with socket.create_connection((host, 22), timeout=2.0):
            pass
    except OSError:
        return None
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", f"root@{host}", "test -d /usr/local/Ascend/cann-9.2.1 && echo OK"],
        env=_ssh_client_env(),
        capture_output=True,
        text=True,
        timeout=8.0,
        check=False,
    )
    if proc.returncode == 0 and "OK" in (proc.stdout or ""):
        return host
    return None


def _pack_profiler_tar() -> bytes:
    repo_root = Path(__file__).resolve().parents[2]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(
            repo_root / "mindie_agent",
            arcname="mindie_agent",
            filter=lambda ti: None if "__pycache__" in ti.name else ti,
        )
    return buf.getvalue()


@pytest.mark.live_npu
def test_live_cann921_npugraph_gear1_and_gear2(request: pytest.FixtureRequest) -> None:
    from tests.conftest import record_live_npu_case_evidence

    host = _probe_live_cann9_host()
    if host is None:
        pytest.skip("MINDIE_LIVE_CANN9_HOST is not configured or unreachable on current network")

    payload_bytes = _pack_profiler_tar()
    remote_script = r"""set -euo pipefail
IDLE_NPUS=($(npu-smi info | grep "No running processes found in NPU" | sed -E "s/.*NPU ([0-9]+).*/\1/" || true))
if [ "${#IDLE_NPUS[@]}" -lt 1 ]; then
  echo "SKIP_NO_IDLE_NPU"
  exit 0
fi
NPU0="${IDLE_NPUS[0]}"

RDIR=$(mktemp -d /tmp/mindie-cann9-cap-XXXXXX)
trap "rm -rf $RDIR" EXIT
tar -xzf - -C "$RDIR"

export HOME="$RDIR/home"
export MINDIE_CONFIG_HOME="$RDIR/cfg"
export MINDIE_DATA_HOME="$RDIR/data"
export MINDIE_DIAGNOSTICS_ROOT="$RDIR/diag"
mkdir -p "$HOME" "$MINDIE_CONFIG_HOME" "$MINDIE_DATA_HOME" "$MINDIE_DIAGNOSTICS_ROOT"

PY=/root/miniconda3/envs/mc2_test/bin/python
export PYTHONPATH="$RDIR:${PYTHONPATH:-}"

cat > "$RDIR/workload_graph.py" << 'PYEOF'
import time
import torch
import torch_npu

x = torch.randn(4096, 4096, device="npu:0", dtype=torch.float16)
w = torch.randn(4096, 4096, device="npu:0", dtype=torch.float16)
for _ in range(2):
    z = torch.matmul(x, w)
torch.npu.synchronize()

g = torch.npu.NPUGraph()
with torch.npu.graph(g):
    y = torch.matmul(x, w)
    y = torch.nn.functional.silu(y)
torch.npu.synchronize()

for step in range(16):
    if step == 0:
        time.sleep(0.030)  # Cold step-0 jitter that SteadyStateGate must skip
    g.replay()
    torch.npu.synchronize()
PYEOF

ASCEND_RT_VISIBLE_DEVICES="$NPU0" "$PY" -m mindie_agent.profiler capture \
  --gear fast \
  --cann-root /usr/local/Ascend/cann-9.2.1 \
  --min-warmup-steps 3 \
  --steady-window-steps 3 \
  --steps 5 \
  --max-cv-pct 25.0 \
  --warmup-timeout-s 30 \
  --capture-timeout-s 20 \
  --output-dir "$RDIR/out_fast" \
  --output "$RDIR/fast.json" \
  -- "$PY" "$RDIR/workload_graph.py" || true

ASCEND_RT_VISIBLE_DEVICES="$NPU0" "$PY" -m mindie_agent.profiler capture \
  --gear deep \
  --cann-root /usr/local/Ascend/cann-9.2.1 \
  --min-warmup-steps 3 \
  --steady-window-steps 3 \
  --steps 5 \
  --max-cv-pct 25.0 \
  --warmup-timeout-s 30 \
  --capture-timeout-s 20 \
  --export-timeout-s 45 \
  --output-dir "$RDIR/out_deep" \
  --output "$RDIR/deep.json" \
  -- "$PY" "$RDIR/workload_graph.py" || true

"$PY" - << 'PYEOF' "$RDIR/fast.json" "$RDIR/deep.json"
import json, sys
fast = json.load(open(sys.argv[1]))
deep = json.load(open(sys.argv[2]))
if fast["status"] != "completed" or deep["status"] != "completed":
    print("DIAG_GEAR12:" + json.dumps({"fast": fast, "deep": deep}))
    sys.exit(1)
print("RESULTS_GEAR12:" + json.dumps({
    "fast_status": fast["status"],
    "fast_contaminated": fast["transient_contaminated"],
    "fast_steps": fast["workers"][0]["captured_steps"],
    "fast_records": fast["workers"][0]["mspti_records_captured"],
    "fast_graph_in_win": fast["workers"][0]["graph_captures_in_window"],
    "fast_hotspots": [h["kernel_name"] for h in fast["workers"][0]["fast_summary"]["hotspots"][:3]],
    "deep_status": deep["status"],
    "deep_contaminated": deep["transient_contaminated"],
    "deep_steps": deep["workers"][0]["captured_steps"],
    "deep_c7_schema": (deep.get("c7_summary") or {}).get("schema_version"),
    "deep_c7_hotspots": [
        {"kernel_name": h["kernel_name"], "call_count": h["call_count"], "input_shapes": h.get("input_shapes")}
        for h in (deep.get("c7_summary") or {}).get("top_hotspot_kernels", [])[:3]
    ],
}))
PYEOF
"""
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", f"root@{host}", remote_script],
        env=_ssh_client_env(),
        input=payload_bytes,
        capture_output=True,
        timeout=85.0,
        check=False,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    if "SKIP_NO_IDLE_NPU" in stdout:
        pytest.skip("all NPUs on live host are currently busy with foreign processes")
    assert proc.returncode == 0, f"remote Gear 1/2 test failed (rc={proc.returncode}):\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"

    marker = "RESULTS_GEAR12:"
    line = next((ln for ln in stdout.splitlines() if ln.startswith(marker)), None)
    assert line is not None, f"missing {marker} in stdout:\n{stdout}"
    res = json.loads(line[len(marker):])

    assert res["fast_status"] == "completed"
    assert res["fast_contaminated"] is False
    assert res["fast_steps"] == 5
    assert res["fast_records"] >= 10
    assert res["fast_graph_in_win"] == 0
    assert any("matmul" in k.lower() for k in res["fast_hotspots"])

    assert res["deep_status"] == "completed"
    assert res["deep_contaminated"] is False
    assert res["deep_steps"] == 5
    assert res["deep_c7_schema"] == "mindie-profile-summary/1"
    matmul_rows = [h for h in res["deep_c7_hotspots"] if "matmul" in h["kernel_name"].lower()]
    assert matmul_rows and matmul_rows[0]["call_count"] == 5
    assert "4096" in str(matmul_rows[0].get("input_shapes") or "")
    assert CAPTURE_SCHEMA == "mindie-native-capture/1"
    record_live_npu_case_evidence(
        request,
        execution_mode="eager",
        backend="shared_lib",
        cli_invoked=True,
    )
    record_live_npu_case_evidence(
        request,
        execution_mode="graph",
        backend="msprof",
        graph_captured=True,
        cli_invoked=True,
    )


@pytest.mark.live_npu
def test_live_cann921_standby_attach_multi_worker() -> None:
    host = _probe_live_cann9_host()
    if host is None:
        pytest.skip("MINDIE_LIVE_CANN9_HOST is not configured or unreachable on current network")

    payload_bytes = _pack_profiler_tar()
    remote_script = r"""set -euo pipefail
IDLE_NPUS=($(npu-smi info | grep "No running processes found in NPU" | sed -E "s/.*NPU ([0-9]+).*/\1/" || true))
if [ "${#IDLE_NPUS[@]}" -lt 1 ]; then
  echo "SKIP_NO_IDLE_NPU"
  exit 0
fi
NPU0="${IDLE_NPUS[0]}"
NPU1="${IDLE_NPUS[1]:-$NPU0}"

RDIR=$(mktemp -d /tmp/mindie-cann9-att-XXXXXX)
SESS_ID="live_attach_$$"
trap 'kill ${W1:-} ${W2:-} 2>/dev/null || true; rm -rf "$RDIR" "/dev/shm/mindie_cap_${SESS_ID}.shm"' EXIT
tar -xzf - -C "$RDIR"

export HOME="$RDIR/home"
export MINDIE_CONFIG_HOME="$RDIR/cfg"
export MINDIE_DATA_HOME="$RDIR/data"
export MINDIE_DIAGNOSTICS_ROOT="$RDIR/diag"
mkdir -p "$HOME" "$MINDIE_CONFIG_HOME" "$MINDIE_DATA_HOME" "$MINDIE_DIAGNOSTICS_ROOT"

PY=/root/miniconda3/envs/mc2_test/bin/python
export PYTHONPATH="$RDIR:${PYTHONPATH:-}"

"$PY" -m mindie_agent.profiler capture \
  --prepare-session "$SESS_ID" \
  --gear fast \
  --cann-root /usr/local/Ascend/cann-9.2.1 \
  --output-dir "$RDIR/out_attach" \
  --output "$RDIR/standby.json"

cat > "$RDIR/standing_worker.py" << 'PYEOF'
import time
import torch
import torch_npu
from mindie_agent.profiler.capture.native_capture_shm import mark_capture_step

x = torch.randn(2048, 2048, device="npu:0", dtype=torch.float16)
w = torch.randn(2048, 2048, device="npu:0", dtype=torch.float16)
deadline = time.monotonic() + 55.0
while time.monotonic() < deadline:
    y = torch.matmul(x, w)
    torch.npu.synchronize()
    mark_capture_step()
    time.sleep(0.015)
PYEOF

eval "$("$PY" -c 'import json, shlex, sys; d=json.load(open(sys.argv[1]))["inject_env"]; print("\n".join(f"export {k}={shlex.quote(v)}" for k,v in d.items()))' "$RDIR/standby.json")"
ASCEND_RT_VISIBLE_DEVICES="$NPU0" "$PY" "$RDIR/standing_worker.py" >/dev/null 2>&1 &
W1=$!
ASCEND_RT_VISIBLE_DEVICES="$NPU1" "$PY" "$RDIR/standing_worker.py" >/dev/null 2>&1 &
W2=$!
unset LD_PRELOAD MINDIE_CAPTURE_SHM_PATH MINDIE_CAPTURE_LIBASCENDCL MINDIE_CAPTURE_LIBMSPTI

"$PY" -m mindie_agent.profiler capture \
  --attach "$SESS_ID" \
  --gear fast \
  --cann-root /usr/local/Ascend/cann-9.2.1 \
  --min-warmup-steps 3 \
  --steady-window-steps 3 \
  --steps 4 \
  --max-cv-pct 25.0 \
  --expected-workers 2 \
  --warmup-timeout-s 30 \
  --capture-timeout-s 15 \
  --output-dir "$RDIR/out_attach" \
  --output "$RDIR/attach.json" || true

"$PY" -m mindie_agent.profiler capture \
  --attach "$SESS_ID" \
  --gear fast \
  --cann-root /usr/local/Ascend/cann-9.2.1 \
  --min-warmup-steps 2 \
  --steady-window-steps 2 \
  --steps 3 \
  --max-cv-pct 25.0 \
  --expected-workers 2 \
  --warmup-timeout-s 30 \
  --capture-timeout-s 15 \
  --output-dir "$RDIR/out_attach" \
  --output "$RDIR/attach_gen2.json" || true

kill "$W1" "$W2" 2>/dev/null || true
wait "$W1" "$W2" 2>/dev/null || true

"$PY" - << 'PYEOF' "$RDIR/attach.json" "$RDIR/attach_gen2.json"
import json, sys
attach = json.load(open(sys.argv[1]))
attach2 = json.load(open(sys.argv[2]))
if attach["status"] != "completed" or attach2["status"] != "completed":
    print("DIAG_ATTACH:" + json.dumps({"g1": attach, "g2": attach2}))
    sys.exit(1)
print("RESULTS_ATTACH:" + json.dumps({
    "attach_status": attach["status"],
    "attach_workers": attach["worker_count"],
    "attach_skew_ms": attach["multi_worker_barrier_skew_ms"],
    "attach_steps": [w["captured_steps"] for w in attach["workers"]],
    "attach2_gen": attach2["generation"],
    "attach2_steps": [w["captured_steps"] for w in attach2["workers"]],
    "attach_records": [w["mspti_records_captured"] for w in attach["workers"]],
    "attach_w0_hotspots": [h["kernel_name"] for h in attach["workers"][0]["fast_summary"]["hotspots"][:2]],
    "attach_w1_hotspots": [h["kernel_name"] for h in attach["workers"][1]["fast_summary"]["hotspots"][:2]],
}))
PYEOF
"""
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", f"root@{host}", remote_script],
        env=_ssh_client_env(),
        input=payload_bytes,
        capture_output=True,
        timeout=60.0,
        check=False,
    )
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    if "SKIP_NO_IDLE_NPU" in stdout:
        pytest.skip("all NPUs on live host are currently busy with foreign processes")
    assert proc.returncode == 0, f"remote Attach test failed (rc={proc.returncode}):\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"

    marker = "RESULTS_ATTACH:"
    line = next((ln for ln in stdout.splitlines() if ln.startswith(marker)), None)
    assert line is not None, f"missing {marker} in stdout:\n{stdout}"
    res = json.loads(line[len(marker):])
    assert res["attach_status"] == "completed"
    assert res["attach_workers"] == 2
    assert res["attach_steps"] == [4, 4]
    assert res["attach2_gen"] == 2
    assert res["attach2_steps"] == [3, 3]
    assert all(r >= 4 for r in res["attach_records"]), res
    assert any("matmul" in k.lower() for k in res["attach_w0_hotspots"])
    assert any("matmul" in k.lower() for k in res["attach_w1_hotspots"])
    assert res["attach_skew_ms"] is not None and res["attach_skew_ms"] < 50.0


def test_session_exclusivity_empty_window_and_overflow_limitations(tmp_path: Path) -> None:
    shm_p = tmp_path / "mindie_cap_dup"
    with (
        CaptureShmSession(shm_p, create=True, unlink_on_close=False),
        pytest.raises(ProfilerUsageError, match="already exists"),
    ):
        CaptureShmSession(shm_p, create=True, unlink_on_close=False)
    shm_p.unlink(missing_ok=True)

    empty_sum = _aggregate_gear1_worker_payload({"interval_count": 0, "operators": []}, top_n=5)
    assert empty_sum["observed_event_span_ms"] is None
    assert empty_sum["device_busy_union_ms"] is None
    assert empty_sum["exposed_comm_ms"] is None
    assert empty_sum["block_activity_ms"]["Attention"] is None
    assert [it["code"] for it in empty_sum["limitations"]] == ["empty_window"]

    ovf_sum = _aggregate_gear1_worker_payload(
        {
            "interval_count": 2,
            "interval_overflow": True,
            "operator_table_overflow": True,
            "operator_records_dropped": 17,
            "observed_event_span_ns": 20_000,
            "device_busy_union_ns": 15_000,
            "device_uncovered_ns": 5_000,
            "exposed_comm_ns": 0,
            "operators": [{"kind": "kernel", "op_type": "MatMul", "name": "MatMulV2", "count": 2, "total_ns": 15_000, "min_ns": 7_000, "max_ns": 8_000}],
        },
        top_n=5,
    )
    assert ovf_sum["operator_table_overflow"] is True
    assert ovf_sum["operator_records_dropped"] == 17
    assert {it["code"] for it in ovf_sum["limitations"]} == {"operator_table_overflow", "interval_overflow"}
