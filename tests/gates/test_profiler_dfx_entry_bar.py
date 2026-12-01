# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage 2A entry-bar gate tests for `mindie_profiler` standalone isolation & Seam S1 DFX contract.

Covers:
- Hermetic standalone execution (`python3 -s -B` with `sys.meta_path` physically blocking
  `mindie_sim`, `mindie_agent`, `ijson`, `torch`, `torch_npu`, `psutil`, `numpy`) across
  `version`, `doctor`, `inventory`, `analyze --source csv`, `sql`, `aclgraph sq-budget`,
  `inspect-op-abi`, `repro-op`, and stdlib `iter_trace_events`.
- Cold-import & zero-`mindie_agent` AST isolation invariant across `src/mindie_profiler/**`.
- Seam S1 `G-DFX` entry-bar contracts (`G-DFX-01`, `G-DFX-02`, `G-DFX-03`, `G-DFX-06`,
  `G-DFX-07`, `G-DFX-08`, `G-DFX-09`) verified against `mindie_profiler` CLI & primitives.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from mindie_agent.core.dfx_trace import DFX_TRACE_SENTINEL, parse_dfx_trace_sentinel
from mindie_agent.core.redact import redact_local

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
PROFILER_SRC = SRC_ROOT / "mindie_profiler"
CI_DIR = REPO_ROOT / "scripts" / "ci"

FIXTURE_SFA_DIR = REPO_ROOT / "tests" / "profiler" / "fixtures" / "r64_sfa_service"
FIXTURE_SFA_CSV = FIXTURE_SFA_DIR / "kernel_details.csv"
FIXTURE_DB = REPO_ROOT / "tests" / "profiler" / "fixtures" / "structure_module" / "capture.db"

REQUIRED_PHASE_KEYS: frozenset[str] = frozenset(
    {
        "discover",
        "schema_probe",
        "window_read",
        "accounting",
        "enrichment",
        "collective_readiness",
        "report_write",
    }
)
REQUIRED_INTEGRITY_KEYS: frozenset[str] = frozenset(
    {
        "dropped_records",
        "dropped_reasons",
        "skipped_corrupt_lines",
        "missing_ranks",
        "incomplete_window",
        "trace_files_found",
        "kernels_parsed",
        "alignment_confidence",
        "index_rebuilt",
    }
)


def _load_ci_module(name: str) -> ModuleType:
    script = CI_DIR / f"{name}.py"
    assert script.is_file(), f"Missing CI gate script: {script}"
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_profiler_subprocess(
    args: list[str],
    *,
    env_extra: dict[str, str] | None = None,
    timeout_s: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
    env.pop("MINDIE_DFX_TRACE", None)
    env.pop("MINDIE_DFX_TRACE_PROTOCOL", None)
    env.pop("MINDIE_DFX_OP_ID", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-s", "-B", "-m", 'mindie_agent.profiler', *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def _find_child_error_line(stderr: str) -> dict[str, Any] | None:
    for line in stderr.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("schema") == "mindie-child-error/1":
            return obj
    return None


# ---------------------------------------------------------------------------
# 1. Hermetic standalone execution (without mindie_sim, mindie_agent, ijson, torch, psutil, numpy)
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_profiler_hermetic_standalone_without_sim_agent_ijson_or_torch(tmp_path: Path) -> None:
    """Block mindie_sim/mindie_agent/ijson/torch/torch_npu/psutil/numpy via sys.meta_path."""
    trace_arr = tmp_path / "trace_array.json"
    trace_arr.write_text(
        json.dumps(
            [
                {"name": "MatmulV3", "ph": "X", "ts": 100.0, "dur": 25.0, "pid": 0, "tid": 1},
                {"name": "Add", "ph": "X", "ts": 130.0, "dur": 5.0, "pid": 0, "tid": 1},
            ]
        ),
        encoding="utf-8",
    )
    trace_obj = tmp_path / "trace_object.json"
    trace_obj.write_text(
        json.dumps(
            {
                "displayTimeUnit": "ns",
                "traceEvents": [
                    {"name": "FlashAttention", "ph": "X", "ts": 200.0, "dur": 40.0, "pid": 0, "tid": 2}
                ],
            }
        ),
        encoding="utf-8",
    )
    local_db = tmp_path / "standalone.db"
    conn = sqlite3.connect(local_db)
    conn.execute("CREATE TABLE kernels (id INTEGER PRIMARY KEY, name TEXT, dur_us REAL)")
    conn.execute("INSERT INTO kernels (name, dur_us) VALUES ('MatmulV3', 12.5)")
    conn.commit()
    conn.close()

    driver = f"""
import contextlib, io, json, sys
from pathlib import Path

BLOCKED = {{"mindie_sim", "mindie_agent", "ijson", "torch", "torch_npu", "psutil", "numpy"}}

class _HermeticBlocker:
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".", 1)[0]
        if root in BLOCKED:
            raise ModuleNotFoundError(f"blocked by hermetic standalone test: {{fullname}}", name=fullname)
        return None

sys.meta_path.insert(0, _HermeticBlocker())
for name in list(sys.modules):
    if name.split(".", 1)[0] in BLOCKED:
        sys.modules.pop(name, None)

from mindie_profiler.__main__ import main
from mindie_profiler.sources.sources_trace_stream import iter_trace_events

def _call(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(argv)
    return rc, out.getvalue(), err.getvalue()

# 1. version
rc, out, err = _call(["version"])
assert rc == 0 and out.strip().startswith("mindie-profiler "), (rc, out, err)
rc, out, err = _call(["version", "--json"])
assert rc == 0 and json.loads(out)["package"] == "mindie-profiler", (rc, out, err)

# 2. doctor (confirms mindie_sim & ijson are unavailable yet doctor succeeds cleanly)
rc, out, err = _call(["doctor"])
assert rc == 0, (rc, out, err)
doc = json.loads(out)
assert doc["status"] == "ok", doc
assert doc["mindie_sim_bridge"]["installed"] is False
assert doc["ijson_backend"]["installed"] is False

# 3. inventory
rc, out, err = _call(["inventory", "--root", {str(FIXTURE_SFA_DIR)!r}])
assert rc == 0 and int(json.loads(out)["rank_count"]) >= 1, (rc, out, err)

# 4. analyze --source csv
rc, out, err = _call(["analyze", "--root", {str(FIXTURE_SFA_CSV)!r}, "--source", "csv", "--full-range"])
assert rc == 0 and json.loads(out)["schema_version"] == "mindie-profile-summary/1", (rc, out, err)

# 5. sql
rc, out, err = _call(["sql", "--db", {str(local_db)!r}, "--query", "SELECT name, dur_us FROM kernels"])
assert rc == 0 and json.loads(out)["row_count"] == 1, (rc, out, err)

# 6. aclgraph sq-budget
rc, out, err = _call(["aclgraph", "sq-budget", "--op-count", "512", "--active-streams-per-graph", "4"])
assert rc == 0, (rc, out, err)
acl = json.loads(out)
assert acl["ok"] == 1 and acl["r"] == "sq-budget" and acl["fits"] == 1

# 7. inspect-op-abi
rc, out, err = _call(["inspect-op-abi", "--list", "--page", "1"])
assert rc == 0 and json.loads(out)["schema"] == "mindie-op-abi-registry/3", (rc, out, err)

# 8. repro-op
rc, out, err = _call(["repro-op", "--abi-id", "builder.absorbed_mla"])
assert rc == 0 and json.loads(out)["abi_id"] == "builder.absorbed_mla", (rc, out, err)

# 9. stdlib iter_trace_events (array root + traceEvents object root) without ijson
ev_arr = list(iter_trace_events(Path({str(trace_arr)!r})))
assert [e["name"] for e in ev_arr] == ["MatmulV3", "Add"], ev_arr
ev_obj = list(iter_trace_events(Path({str(trace_obj)!r})))
assert [e["name"] for e in ev_obj] == ["FlashAttention"], ev_obj

leaked = sorted(BLOCKED & {{m.split(".", 1)[0] for m in sys.modules}})
assert not leaked, f"Leaked blocked modules: {{leaked}}"
print("HERMETIC_STANDALONE_OK")
"""
    env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
    proc = subprocess.run(
        [sys.executable, "-s", "-B", "-c", driver],
        env=env,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "HERMETIC_STANDALONE_OK" in proc.stdout


@pytest.mark.tier0
def test_profiler_zero_mindie_agent_and_zero_top_level_optional_imports() -> None:
    'Enforce zero mindie_agent imports and zero top-level torch/ijson/psutil/numpy/mindie_sim in mindie_agent/profiler/.'
    forbidden_anywhere = {"mindie_agent"}
    forbidden_top_level = {"torch", "torch_npu", "ijson", "numpy", "psutil", "mindie_sim"}
    violations: list[str] = []

    for py_file in sorted(PROFILER_SRC.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)

        # Top-level forbidden optional/device imports
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in forbidden_top_level:
                        violations.append(f"{rel}:{node.lineno}: forbidden top-level import {root!r}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root = node.module.split(".", 1)[0]
                if root in forbidden_top_level:
                    violations.append(f"{rel}:{node.lineno}: forbidden top-level from-import {root!r}")

        # Zero mindie_agent imports anywhere (including lazy or importlib.import_module)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] in forbidden_anywhere:
                        violations.append(f"{rel}:{node.lineno}: forbidden import {alias.name!r}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split(".", 1)[0] in forbidden_anywhere:
                    violations.append(f"{rel}:{node.lineno}: forbidden from-import {node.module!r}")
            elif isinstance(node, ast.Call):
                func = node.func
                is_imp = (
                    isinstance(func, ast.Attribute) and func.attr == "import_module"
                ) or (isinstance(func, ast.Name) and func.id == "import_module")
                if (
                    is_imp
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and node.args[0].value.split(".", 1)[0] in forbidden_anywhere
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden dynamic import {node.args[0].value!r}"
                    )

    assert violations == [], 'Isolation violations in mindie_agent/profiler:\n' + "\n".join(violations)


# ---------------------------------------------------------------------------
# 2. G-DFX-01: Static AST checks on src/mindie_profiler/
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_g_dfx_01_static_ast_checks_on_profiler() -> None:
    """G-DFX-01: _dfx_trace.py present + zero DFX001-005, zero kill(0), zero TimeoutError ordering bugs."""
    assert (PROFILER_SRC / "sources" / "_dfx_trace.py").is_file(), (
        'Seam S1 requires mindie_agent/profiler/sources/_dfx_trace.py'
    )

    dfx_gate = _load_ci_module("check_dfx_no_silent_suppression")
    dfx_hits = dfx_gate.check_repo(REPO_ROOT, target=PROFILER_SRC)
    assert dfx_hits == [], "G-DFX-01 silent suppression violations:\n" + "\n".join(dfx_hits)

    kill0_gate = _load_ci_module("check_no_raw_kill0")
    kill0_hits: list[str] = []
    for py_file in sorted(PROFILER_SRC.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        kill0_hits.extend(kill0_gate._scan_file(py_file, py_file.relative_to(REPO_ROOT).as_posix()))
    assert kill0_hits == [], "G-DFX-01 raw os.kill(pid, 0) violations:\n" + "\n".join(kill0_hits)

    to_gate = _load_ci_module("check_timeout_before_oserror")
    to_hits: list[str] = []
    for py_file in sorted(PROFILER_SRC.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        to_hits.extend(to_gate.scan_file(py_file, py_file.relative_to(REPO_ROOT).as_posix()))
    assert to_hits == [], "G-DFX-01 except TimeoutError/OSError ordering violations:\n" + "\n".join(to_hits)


# ---------------------------------------------------------------------------
# 3. G-DFX-02: Pure JSON stdout under MINDIE_DFX_TRACE=1 / MINDIE_DFX_TRACE_PROTOCOL=1
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.parametrize("env_key", ["MINDIE_DFX_TRACE", "MINDIE_DFX_TRACE_PROTOCOL"])
def test_g_dfx_02_pure_json_stdout_under_dfx_trace_env(env_key: str) -> None:
    """G-DFX-02: Stdout stays pure valid JSON while telemetry goes to stderr sentinel."""
    op_id = f"op_dfx02_{uuid.uuid4().hex[:10]}"
    proc = _run_profiler_subprocess(
        ["analyze", "--root", str(FIXTURE_SFA_CSV), "--source", "csv", "--full-range"],
        env_extra={env_key: "1", "MINDIE_DFX_OP_ID": op_id},
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert isinstance(payload, dict)
    assert payload["schema_version"] == "mindie-profile-summary/1"
    assert DFX_TRACE_SENTINEL not in proc.stdout

    sentinel = parse_dfx_trace_sentinel(proc.stderr)
    assert sentinel is not None, f"Missing {DFX_TRACE_SENTINEL} sentinel under {env_key}=1; stderr={proc.stderr!r}"
    assert sentinel["schema"] == "mindie-dfx-child/1"
    assert sentinel["component"] == "mindie_profiler"
    assert sentinel["op_id"] == op_id


# ---------------------------------------------------------------------------
# 4. G-DFX-03: Random MINDIE_DFX_OP_ID echoed on both success and failure
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_g_dfx_03_random_op_id_echo_on_success_and_failure(tmp_path: Path) -> None:
    """G-DFX-03: Random MINDIE_DFX_OP_ID is echoed verbatim on success and failure."""
    ok_op_id = f"op_ok_{uuid.uuid4().hex[:12]}"
    ok_proc = _run_profiler_subprocess(
        ["inventory", "--root", str(FIXTURE_SFA_DIR)],
        env_extra={"MINDIE_DFX_TRACE": "1", "MINDIE_DFX_OP_ID": ok_op_id},
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    ok_trace = parse_dfx_trace_sentinel(ok_proc.stderr)
    assert ok_trace is not None, f"Missing sentinel on success: {ok_proc.stderr!r}"
    assert ok_trace["op_id"] == ok_op_id
    assert ok_trace["exit_code"] == 0

    fail_op_id = f"op_fail_{uuid.uuid4().hex[:12]}"
    missing_root = tmp_path / "does_not_exist_dir"
    fail_proc = _run_profiler_subprocess(
        ["analyze", "--root", str(missing_root), "--full-range"],
        env_extra={"MINDIE_DFX_TRACE": "1", "MINDIE_DFX_OP_ID": fail_op_id},
    )
    assert fail_proc.returncode != 0
    fail_trace = parse_dfx_trace_sentinel(fail_proc.stderr)
    assert fail_trace is not None, f"Missing sentinel on failure: {fail_proc.stderr!r}"
    assert fail_trace["op_id"] == fail_op_id
    assert fail_trace["exit_code"] == fail_proc.returncode


# ---------------------------------------------------------------------------
# 5. G-DFX-06: 7 phase_timings_ms + lock_wait_ms + 9 profiler_integrity keys
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_g_dfx_06_phase_timings_lock_wait_and_profiler_integrity() -> None:
    """G-DFX-06: Analyze emits all 7 phase_timings_ms, lock_wait_ms, lock_key, and 9 profiler_integrity keys."""
    op_id = f"op_dfx06_{uuid.uuid4().hex[:10]}"
    proc = _run_profiler_subprocess(
        ["analyze", "--root", str(FIXTURE_SFA_CSV), "--source", "csv", "--full-range"],
        env_extra={"MINDIE_DFX_TRACE": "1", "MINDIE_DFX_OP_ID": op_id},
    )
    assert proc.returncode == 0, proc.stderr
    sentinel = parse_dfx_trace_sentinel(proc.stderr)
    assert sentinel is not None, f"Missing sentinel in stderr: {proc.stderr!r}"

    for key in ("schema", "component", "op_id", "command", "exit_code", "degraded", "degraded_reasons", "lock_wait_ms", "lock_key"):
        assert key in sentinel, f"Sentinel missing required Seam S1 key {key!r}: {sentinel}"
    assert sentinel["schema"] == "mindie-dfx-child/1"
    assert sentinel["component"] == "mindie_profiler"
    assert sentinel["op_id"] == op_id
    assert sentinel["command"] == "analyze"
    assert sentinel["exit_code"] == 0
    assert isinstance(sentinel["degraded"], bool)
    assert isinstance(sentinel["degraded_reasons"], list)
    assert isinstance(sentinel["lock_wait_ms"], (int, float)) and sentinel["lock_wait_ms"] >= 0

    phases = sentinel.get("phase_timings_ms")
    assert isinstance(phases, dict), f"phase_timings_ms must be a dict: {sentinel}"
    missing_phases = REQUIRED_PHASE_KEYS - set(phases.keys())
    assert not missing_phases, f"Missing required phase_timings_ms keys: {sorted(missing_phases)}"
    for phase_name in REQUIRED_PHASE_KEYS:
        val = phases[phase_name]
        assert isinstance(val, (int, float)) and val >= 0, f"Invalid timing for {phase_name}: {val!r}"

    integrity = sentinel.get("profiler_integrity")
    assert isinstance(integrity, dict), f"profiler_integrity must be a dict: {sentinel}"
    missing_integrity = REQUIRED_INTEGRITY_KEYS - set(integrity.keys())
    assert not missing_integrity, f"Missing required profiler_integrity keys: {sorted(missing_integrity)}"


# ---------------------------------------------------------------------------
# 6. G-DFX-07: Corrupt trace degraded/dropped_records & bounded lock timeout
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_g_dfx_07_corrupt_trace_degraded_and_bounded_lock_timeout(tmp_path: Path) -> None:
    """G-DFX-07: Bounded exclusive_lock raises ProfilerLockTimeoutError; corrupt input surfaces degraded/dropped_records."""
    from mindie_agent.profiler.sources import events as prof_events
    from mindie_agent.profiler.sources.events import ProfilerQueryError, ProfilerSchemaError
    from mindie_agent.profiler.sources.sources_trace_stream import iter_trace_events
    from mindie_agent.profiler.sources.storage_locks import exclusive_lock

    # Part A: ProfilerLockTimeoutError contract & real cross-process bounded timeout
    assert hasattr(prof_events, "ProfilerLockTimeoutError"), (
        'Seam S1 requires mindie_agent.profiler.sources.events.ProfilerLockTimeoutError'
    )
    lock_timeout_cls = prof_events.ProfilerLockTimeoutError
    assert issubclass(lock_timeout_cls, ProfilerQueryError)

    lock_path = tmp_path / "contended.lock"
    ready_file = tmp_path / "lock_ready"
    holder_code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from mindie_profiler.sources.storage_locks import exclusive_lock\n"
        f"with exclusive_lock({str(lock_path)!r}, blocking=True, require_os=True):\n"
        f"    Path({str(ready_file)!r}).write_text('1', encoding='utf-8')\n"
        "    time.sleep(3.0)\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-s", "-B", "-c", holder_code],
        env={**os.environ, "PYTHONPATH": str(SRC_ROOT)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.is_file() and time.monotonic() < deadline:
            assert holder.poll() is None, f"Lock holder exited early: {holder.stderr.read()}"
            time.sleep(0.02)
        assert ready_file.is_file(), "Lock holder did not acquire lock in time"

        t0 = time.monotonic()
        with (
            pytest.raises(lock_timeout_cls),
            exclusive_lock(lock_path, blocking=True, require_os=True, timeout_s=0.15),
        ):
            raise AssertionError("exclusive_lock must not yield True under OS lock contention")
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0, f"Lock timeout was not bounded ({elapsed:.2f}s)"
    finally:
        holder.terminate()
        try:
            holder.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            holder.kill()
            holder.wait(timeout=3.0)

    # Part B: Corrupt CSV input surfaces degraded=True + non-zero dropped/corrupt integrity count
    src_lines = FIXTURE_SFA_CSV.read_text(encoding="utf-8").splitlines()
    corrupt_csv = tmp_path / "corrupt_kernel_details.csv"
    corrupt_csv.write_text(
        "\n".join([src_lines[0], src_lines[1], "CORRUPT_OP,NOT_A_NUM,BAD_ROW,INVALID"]) + "\n",
        encoding="utf-8",
    )
    op_id = f"op_dfx07_{uuid.uuid4().hex[:10]}"
    proc = _run_profiler_subprocess(
        ["analyze", "--root", str(corrupt_csv), "--source", "csv", "--full-range"],
        env_extra={"MINDIE_DFX_TRACE": "1", "MINDIE_DFX_OP_ID": op_id},
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report.get("degraded") is True, f"Expected report['degraded']=True on corrupt row: {report.get('limitations')}"
    sentinel = parse_dfx_trace_sentinel(proc.stderr)
    assert sentinel is not None, f"Missing sentinel on degraded analyze: {proc.stderr!r}"
    assert sentinel["degraded"] is True
    integrity = sentinel["profiler_integrity"]
    assert int(integrity["dropped_records"]) > 0 or int(integrity["skipped_corrupt_lines"]) > 0

    # Part C: Oversized (> 50 MiB) corrupt trace file fails loudly with ProfilerSchemaError (zero OOM replay)
    oversized_trace = tmp_path / "oversized_corrupt_trace.json"
    with oversized_trace.open("wb") as fh:
        fh.write(b'[{"name":"k0","ph":"X","ts":1,"dur":1},')
        fh.seek(51 * 1024 * 1024)
        fh.write(b"CORRUPT_TAIL")
    with pytest.raises(ProfilerSchemaError):
        list(iter_trace_events(oversized_trace))


# ---------------------------------------------------------------------------
# 7. G-DFX-08: mindie-child-error/1 schema + exit-code split (usage=2 vs OSError/Query=1)
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_g_dfx_08_child_error_schema_and_exit_code_split(tmp_path: Path) -> None:
    """G-DFX-08: Usage errors -> exit 2, OSError/ProfilerQueryError -> exit 1, both emit mindie-child-error/1."""
    # 1. ProfilerUsageError -> exit 2 (analyze without explicit window)
    usage_op_id = f"op_usage_{uuid.uuid4().hex[:10]}"
    usage_proc = _run_profiler_subprocess(
        ["analyze", "--root", str(FIXTURE_SFA_CSV), "--source", "csv"],
        env_extra={"MINDIE_DFX_TRACE": "1", "MINDIE_DFX_OP_ID": usage_op_id},
    )
    assert usage_proc.returncode == 2, f"Expected exit 2 for usage error, got {usage_proc.returncode}: {usage_proc.stderr}"
    usage_err = _find_child_error_line(usage_proc.stderr)
    assert usage_err is not None, f"Missing mindie-child-error/1 JSON line in stderr: {usage_proc.stderr!r}"
    assert usage_err["component"] == "mindie_profiler"
    assert usage_err["op_id"] == usage_op_id
    assert usage_err["exit_code"] == 2
    assert isinstance(usage_err.get("error_type"), str) and usage_err["error_type"]
    assert isinstance(usage_err.get("message"), str) and usage_err["message"]

    # 2. ProfilerQueryError -> exit 1 (corrupt SQLite DB)
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"NOT_A_VALID_SQLITE_DATABASE_HEADER_BYTES")
    query_op_id = f"op_query_{uuid.uuid4().hex[:10]}"
    query_proc = _run_profiler_subprocess(
        ["sql", "--db", str(corrupt_db), "--query", "SELECT 1"],
        env_extra={"MINDIE_DFX_TRACE": "1", "MINDIE_DFX_OP_ID": query_op_id},
    )
    assert query_proc.returncode == 1, (
        f"Expected exit 1 for corrupt DB/query error, got {query_proc.returncode}: {query_proc.stderr}"
    )
    query_err = _find_child_error_line(query_proc.stderr)
    assert query_err is not None, f"Missing mindie-child-error/1 JSON line in stderr: {query_proc.stderr!r}"
    assert query_err["component"] == "mindie_profiler"
    assert query_err["op_id"] == query_op_id
    assert query_err["exit_code"] == 1
    assert isinstance(query_err.get("error_type"), str) and query_err["error_type"]
    assert isinstance(query_err.get("message"), str) and query_err["message"]

    # 3. OSError -> exit 1 (--output pointing to an existing directory triggers IsADirectoryError)
    out_dir = tmp_path / "existing_dir_not_file"
    out_dir.mkdir()
    os_op_id = f"op_oserr_{uuid.uuid4().hex[:10]}"
    os_proc = _run_profiler_subprocess(
        [
            "analyze",
            "--root",
            str(FIXTURE_SFA_CSV),
            "--source",
            "csv",
            "--full-range",
            "--output",
            str(out_dir),
        ],
        env_extra={"MINDIE_DFX_TRACE": "1", "MINDIE_DFX_OP_ID": os_op_id},
    )
    assert os_proc.returncode == 1, (
        f"Expected exit 1 for OSError, got {os_proc.returncode}: {os_proc.stderr}"
    )
    os_err = _find_child_error_line(os_proc.stderr)
    assert os_err is not None, f"Missing mindie-child-error/1 JSON line on OSError: {os_proc.stderr!r}"
    assert os_err["component"] == "mindie_profiler"
    assert os_err["op_id"] == os_op_id
    assert os_err["exit_code"] == 1
    assert isinstance(os_err.get("error_type"), str) and os_err["error_type"]
    assert isinstance(os_err.get("message"), str) and os_err["message"]


# ---------------------------------------------------------------------------
# 8. G-DFX-09: Sentinel size budget <= 2,048 B ASCII & zero PII leak
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_g_dfx_09_sentinel_size_budget_ascii_and_zero_pii_leak() -> None:
    """G-DFX-09: __MINDIE_DFX_TRACE__ line is single ASCII line <= 2,048 B with zero PII leaks."""
    op_id = f"op_dfx09_{uuid.uuid4().hex[:10]}"
    proc = _run_profiler_subprocess(
        ["analyze", "--root", str(FIXTURE_SFA_CSV), "--source", "csv", "--full-range"],
        env_extra={"MINDIE_DFX_TRACE": "1", "MINDIE_DFX_OP_ID": op_id},
    )
    assert proc.returncode == 0, proc.stderr

    sentinel_lines = [
        line.strip()
        for line in proc.stderr.splitlines()
        if line.strip().startswith(DFX_TRACE_SENTINEL)
    ]
    assert len(sentinel_lines) == 1, f"Expected exactly 1 sentinel line, found {len(sentinel_lines)}: {proc.stderr!r}"
    raw_line = sentinel_lines[0]
    assert raw_line.isascii(), f"Sentinel line must be pure ASCII: {raw_line!r}"
    assert len(raw_line.encode("utf-8")) <= 2048, f"Sentinel exceeds 2,048 B: {len(raw_line.encode('utf-8'))}"
    assert raw_line.startswith(f"{DFX_TRACE_SENTINEL} {{"), f"Sentinel must be space-separated: {raw_line[:60]!r}"

    redacted, _ = redact_local(raw_line)
    assert not redacted.findings, f"PII/secret leaked in DFX sentinel: {redacted.findings}"
