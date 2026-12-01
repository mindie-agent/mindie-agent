# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""L2 provenance and measured receipts for single-op reproducers."""

from __future__ import annotations

import json
import statistics
import sys
from types import SimpleNamespace

import pytest
from mindie_agent.profiler.repro import repro_op
from native_abi_fixtures import paged_binding, paged_row

_A5 = "Ascend950DT_9582"
_A5_L2_BYTES = 134217728


@pytest.mark.parametrize(("hardware", "override", "capacity", "source"), [
    (_A5, None, _A5_L2_BYTES, "hardware_preset"),
    ("UnknownAscendSku", None, None, "unknown"),
    (_A5, 1048576, 1048576, "explicit_arg"),
])
def test_generation_records_l2_provenance(hardware, override, capacity, source):
    result = repro_op.generate_single_op_reproducer(
        paged_binding(), hardware=hardware, l2_bytes=override,
    )
    gate = result["manifest"]["gate"]
    assert gate["l2_bytes"] == capacity
    assert gate["l2_source"] == source
    if source == "unknown":
        assert hardware in gate["l2_reason"]


def test_capture_row_hardware_survives_binding(tmp_path, capsys):
    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps({"ops": [paged_row(chip=_A5)]}), encoding="utf-8")
    assert repro_op.main(["--capture", str(capture)]) == 0
    gate = json.loads(capsys.readouterr().out)["manifest"]["gate"]
    assert gate["l2_bytes"] == _A5_L2_BYTES
    assert gate["l2_source"] == "hardware_preset"


def test_host_probe_uses_visible_physical_device(monkeypatch):
    smi = b"""
| NPU Name | Health | Power(W) Temp(C) |
| Chip Phy-ID | Bus-Id | AICore(%) HBM-Usage(MB) |
+===+===+===+
| 0 910B4 | OK | 82.5 40 |
| 0 0 | 0000:C1:00.0 | 6 50/32768 |
| 1 950DT_9582 | OK | 82.5 40 |
| 0 18 | 0000:C2:00.0 | 6 50/98304 |
"""
    monkeypatch.setattr(repro_op, "which_native", lambda cmd, **_kwargs: f"/fake/{cmd}")

    def run(spec):
        assert spec.argv == ("/fake/npu-smi", "info")
        assert dict(spec.env_overrides)["ASCEND_RT_VISIBLE_DEVICES"] == "18,0"
        return SimpleNamespace(timed_out=False, exit_code=0, stdout_truncated=False, stdout=smi)

    monkeypatch.setattr(repro_op, "run_owned", run)
    gate = repro_op._resolve_repro_l2(None, None, probe_env={"ASCEND_RT_VISIBLE_DEVICES": "18,0"})
    assert gate["l2_bytes"] == _A5_L2_BYTES
    assert gate["l2_source"] == "device_probe"


@pytest.mark.parametrize(("status", "reason", "clocks", "allocations", "hardware"), [
    ("unstable", "cv_exceeded_threshold", (1600, 1600), (64, 64), None),
    ("unstable_allocation", "unstable_allocation", (1600, 1600), (64, 128), None),
    ("clock_unavailable", "clock_unavailable", (None, 1600), (64, 64), "UnknownAscendSku"),
])
def test_capture_run_reports_unqualified_statistics(
    status, reason, clocks, allocations, hardware, tmp_path, monkeypatch, capsys,
):
    binding = tmp_path / "binding.json"
    binding.write_text(json.dumps(paged_binding()), encoding="utf-8")
    monkeypatch.setattr(repro_op, "which_native", lambda *_args, **_kwargs: None)
    clock_values = iter(clocks)
    allocation_values = iter(allocations)
    samples = [10.0, 30.0] * 6

    def device_name(ordinal):
        assert ordinal == 0
        assert hardware is None
        return _A5

    fake_npu = SimpleNamespace(
        get_device_name=device_name, memory_allocated=lambda: next(allocation_values),
    )
    fake_torch = SimpleNamespace(npu=fake_npu, int8=object(), zeros=lambda *_args, **_kwargs: object())
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=fake_npu))

    def execute(path, *, env, dry_run, timeout_s):
        namespace = {"__name__": "w13_generated_repro"}
        exec(path.read_text(encoding="utf-8"), namespace)

        def measure(_run, _reset, _warmup, _iters, _flush, max_cv_pct, *, flush_bytes):
            gate = namespace["steady_state"](samples, max_cv_pct)
            return samples, gate, 0, {
                "flush_invocations": len(samples), "flush_bytes": len(samples) * flush_bytes,
                "flush_min_bytes": flush_bytes,
            }

        namespace.update(
            allocate=lambda _occurrence: ({}, {}, {}),
            _apply_metadata=lambda *_args: None,
            _npu_smi=lambda: {"aic_mhz": next(clock_values)},
            _measure=measure,
        )
        assert not dry_run
        rc = namespace["main"]([])
        return {"returncode": rc, "result": json.loads(capsys.readouterr().out)}

    monkeypatch.setattr(repro_op, "_execute_repro_script", execute)
    args = ["--row", str(binding), "--run", "--flush-mb", "128",
            "--max-cv-pct", "5" if status == "unstable" else "100"]
    if hardware is not None:
        args.extend(("--hardware", hardware))
    assert repro_op.main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["generation_status"] == "ready"
    assert summary["status"] == status
    assert summary["execution"]["returncode"] == 0
    receipt = summary["execution"]["result"]
    assert receipt["status"] == status
    assert receipt["unstable_reason"] == reason
    assert receipt["gate"]["qualified"] is False
    assert receipt["samples"] == len(samples)
    assert receipt["samples_used"] == 0
    assert receipt["p50_us"] == 20.0
    assert receipt["p90_us"] == pytest.approx(30.0)
    assert receipt["min_us"] == 10.0
    assert receipt["max_us"] == 30.0
    assert receipt["cv_pct"] == pytest.approx(statistics.stdev(samples) / 20.0 * 100)
    cache = receipt["cache"]
    if hardware is None:
        assert cache["l2_bytes"] == _A5_L2_BYTES
        assert cache["l2_source"] == "device_probe"
        assert cache["cold_verified"] is True
    else:
        assert cache["l2_bytes"] is None
        assert cache["l2_source"] == "unknown"
        assert cache["cold_verified"] is False


def test_run_without_parseable_receipt_fails_closed(tmp_path, monkeypatch, capsys):
    binding = tmp_path / "binding.json"
    binding.write_text(json.dumps(paged_binding()), encoding="utf-8")
    monkeypatch.setattr(
        repro_op,
        "_execute_repro_script",
        lambda *_args, **_kwargs: {"returncode": 0, "result": None, "stderr": "no receipt"},
    )
    rc = repro_op.main(["--row", str(binding), "--run", "--hardware", _A5])
    assert rc != 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["generation_status"] == "ready"
    assert summary["status"] == "failed"


def test_repro_op_resolves_distinct_torch_npu_python_from_path_or_explicit_flag(
    tmp_path, monkeypatch, capsys,
):
    import os
    from mindie_agent.profiler.sources.errors import ProfilerUsageError

    binding = tmp_path / "binding.json"
    binding.write_text(json.dumps(paged_binding()), encoding="utf-8")
    bin_dir = tmp_path / "runtime_bin"
    bin_dir.mkdir()
    runtime_py = bin_dir / "python3"
    runtime_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(runtime_py, 0o755)

    # 1. Explicit --python validation fails loudly if non-executable or lacking torch_npu
    missing_py = tmp_path / "missing_python"
    with pytest.raises(ProfilerUsageError, match="not an executable file"):
        repro_op._resolve_repro_python(str(missing_py), env={})

    monkeypatch.setattr(
        repro_op,
        "_python_has_torch_npu",
        lambda exe, *, env: os.path.abspath(exe) == os.path.abspath(str(runtime_py)),
    )
    with pytest.raises(ProfilerUsageError, match="cannot import torch and torch_npu"):
        repro_op._resolve_repro_python(sys.executable, env={})
    assert repro_op._resolve_repro_python(str(runtime_py), env={}) == str(runtime_py)

    # 2. When sys.executable lacks torch_npu, resolve distinct runtime python from PATH
    assert repro_op._resolve_repro_python(None, env={"PATH": str(bin_dir)}) == str(runtime_py)

    # 3. Fails loudly with actionable --python hint when no candidate has torch_npu
    with pytest.raises(ProfilerUsageError, match="--python /path/to/torch_npu/python3"):
        repro_op._resolve_repro_python(None, env={"PATH": ""})

    # 4. --run with --python forwards explicit interpreter to _execute_repro_script
    seen = {}

    def fake_exec(script_path, *, env, dry_run=False, timeout_s=None, python_executable=None):
        seen["python_executable"] = python_executable
        return {"returncode": 0, "script_path": str(script_path), "result": {"status": "ok"}, "stderr": ""}

    monkeypatch.setattr(repro_op, "_execute_repro_script", fake_exec)
    assert repro_op.main(["--row", str(binding), "--run", "--python", str(runtime_py)]) == 0
    assert seen["python_executable"] == str(runtime_py)
    assert json.loads(capsys.readouterr().out)["status"] == "ok"


def test_repro_op_bare_python_name_path_isolation_and_blocked_main(
    tmp_path, monkeypatch, capsys,
):
    import os

    bin_dir = tmp_path / "custom_bin"
    bin_dir.mkdir()
    runtime_py = bin_dir / "python3"
    runtime_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(runtime_py, 0o755)

    # 1. Explicit empty PATH does not leak host os.environ["PATH"]
    assert repro_op._candidate_pythons(env={"PATH": ""}) == []

    # 2. Bare command name "--python python3" resolves against env["PATH"] via which_native(path=...)
    monkeypatch.setattr(
        repro_op,
        "_python_has_torch_npu",
        lambda exe, *, env: os.path.abspath(exe) == os.path.abspath(str(runtime_py)),
    )
    assert repro_op._resolve_repro_python("python3", env={"PATH": str(bin_dir)}) == str(runtime_py)

    # 3. Missing --python under repro_op.main(..., --run) fails cleanly with structured blocked receipt (rc=4)
    missing = tmp_path / "nonexistent" / "python3"
    rc = repro_op.main(["--abi-id", "builder.fused_recurrent_kda", "--run", "--python", str(missing)])
    assert rc == 4
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["schema"] == repro_op.REPRO_SCHEMA
    assert blocked["status"] == "blocked"
    assert "not an executable file" in blocked["reason"]
