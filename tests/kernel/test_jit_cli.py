# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock CLI, combo-validator, dry-run, and capability-probe tests for `mindie kernel jit`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mindie_agent.cli.kernel import parser as kernel_parser
from mindie_agent.cli.kernel import run as kernel_run
from mindie_agent.cli.kernel_requests import KERNEL_COMBO_VALIDATORS, resolve_jit_request
from mindie_agent.contracts.jit import JitCandidateSpec, JitSessionPlan
from mindie_agent.contracts.kernel import KERNEL_CODEC, Role
from mindie_agent.core.outcome import ExitCode

from .records import ABI


def _write_plan(
    tmp_path: Path,
    *,
    hbm_budget_bytes: int = 64 * 1024 * 1024,
    cand_a_hbm: int | None = 1024 * 1024,
    cand_b_hbm: int | None = 1024 * 1024,
    baseline_hbm_used_bytes: int | None = 256 * 1024,
    graph_pool_bytes_per_gen: int | None = 128 * 1024,
    shadow_state_bytes: int | None = 64 * 1024,
    capture_temp_bytes: int | None = 64 * 1024,
    same_params_collision: bool = False,
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    src = tmp_path / "kernel.asc"
    abi = tmp_path / "abi.json"
    src.write_text("// clean-room asc\n", encoding="utf-8", newline="\n")
    abi.write_bytes(KERNEL_CODEC.dumps(ABI))
    params_b = (("BK", "64"), ("BM", "64")) if same_params_collision else (("BK", "64"), ("BM", "128"))
    plan = JitSessionPlan(
        session_id="cli-jit-test",
        sku="Ascend950DT_9582",
        worker_id="worker-cli-0",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=hbm_budget_bytes,
        cache_root=str(tmp_path / "cache"),
        sdk="cann-9.3.0",
        candidates=(
            JitCandidateSpec(
                candidate_id="A",
                logical_entry="mix_epilogue",
                template_id="gemm_v1",
                specialization_params=(("BK", "64"), ("BM", "64")),
                source_path=str(src),
                abi_path=str(abi),
                sku="Ascend950DT_9582",
                is_mix=True,
                estimated_hbm_bytes=cand_a_hbm,
            ),
            JitCandidateSpec(
                candidate_id="B",
                logical_entry="mix_epilogue",
                template_id="gemm_v1",
                specialization_params=params_b,
                source_path=str(src),
                abi_path=str(abi),
                sku="Ascend950DT_9582",
                is_mix=True,
                estimated_hbm_bytes=cand_b_hbm,
            ),
        ),
        sequence=("A", "B", "A"),
        baseline_hbm_used_bytes=baseline_hbm_used_bytes,
        graph_pool_bytes_per_gen=graph_pool_bytes_per_gen,
        shadow_state_bytes=shadow_state_bytes,
        capture_temp_bytes=capture_temp_bytes,
    )
    plan_path = tmp_path / "jit_plan.json"
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8", newline="\n")
    return plan_path


@pytest.mark.tier0
def test_kernel_jit_cli_schema_and_combo_validation(capsys: pytest.CaptureFixture[str]) -> None:
    """`mindie kernel jit --schema` succeeds and pure combo validator catches every invalid flag pair."""
    assert ("kernel", "jit") in KERNEL_COMBO_VALIDATORS
    p = kernel_parser()

    with pytest.raises(SystemExit) as exc_info:
        p.parse_args(["jit", "--schema"])
    assert exc_info.value.code == 0
    schema_doc = json.loads(capsys.readouterr().out)
    assert schema_doc["schema"] == "mindie-cli-schema/1"

    # Valid combos
    req_run = resolve_jit_request(p.parse_args(["jit", "--plan", "/work/plan.json", "--benchmark-samples", "5", "--timeout", "60"]))
    assert req_run.mode == "run_plan" and req_run.benchmark_samples == 5 and req_run.timeout_s == 60.0
    req_dry = resolve_jit_request(p.parse_args(["jit", "--plan", "/work/plan.json", "--dry-run"]))
    assert req_dry.mode == "dry_run" and req_dry.read_only is True
    req_probe = resolve_jit_request(p.parse_args(["jit", "--probe-capabilities"]))
    assert req_probe.mode == "probe_capabilities" and req_probe.read_only is True

    # Invalid combos strictly rejected zero-I/O
    invalid_argvs = (
        ["jit"],
        ["jit", "--plan", "/work/plan.json", "--probe-capabilities"],
        ["jit", "--probe-capabilities", "--dry-run"],
        ["jit", "--probe-capabilities", "--benchmark-samples", "2"],
        ["jit", "--probe-capabilities", "--timeout", "30"],
        ["jit", "--plan", "/work/plan.json", "--dry-run", "--benchmark-samples", "2"],
        ["jit", "--plan", "/work/plan.json", "--dry-run", "--no-graph-capture"],
        ["jit", "--plan", "/work/plan.json", "--benchmark-samples", "0"],
        ["jit", "--plan", "/work/plan.json", "--timeout", "0"],
        ["jit", "--plan", "/work/plan.json", "--timeout", "601"],
    )
    for argv in invalid_argvs:
        ns = p.parse_args(argv)
        with pytest.raises(ValueError):
            resolve_jit_request(ns)


@pytest.mark.tier0
def test_kernel_jit_cli_dry_run_positive_writes_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`mindie kernel jit --plan P --dry-run --json` validates symbols, MIX pairs, and dual-residency HBM."""
    plan_path = _write_plan(tmp_path)
    out_path = tmp_path / "dry_report.json"
    rc = kernel_run(["jit", "--plan", str(plan_path), "--dry-run", "--out", str(out_path), "--json"])
    assert rc == int(ExitCode.OK)
    doc = json.loads(capsys.readouterr().out)
    assert doc["outcome"] == "succeeded"
    payload = doc["payload"]
    assert payload["passed"] is True
    assert payload["symbol_collisions"] == []
    assert payload["candidate_symbols"]["A"]["physical_entry"] != payload["candidate_symbols"]["B"]["physical_entry"]
    assert len(payload["candidate_symbols"]["A"]["metadata_sections"]) == 2
    assert out_path.is_file()
    disk_doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert disk_doc["passed"] is True


@pytest.mark.tier0
def test_kernel_jit_cli_dry_run_rejects_hbm_overflow_and_symbol_collision(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Negative CLI gate: rejects dual-residency HBM overflow and colliding physical symbols with ExitCode 3."""
    overflow_plan = _write_plan(
        tmp_path / "overflow",
        hbm_budget_bytes=4 * 1024 * 1024,
        cand_a_hbm=3 * 1024 * 1024,
        cand_b_hbm=3 * 1024 * 1024,
    )
    rc_hbm = kernel_run(["jit", "--plan", str(overflow_plan), "--dry-run", "--json"])
    assert rc_hbm == int(ExitCode.DOMAIN_GATE_3)
    hbm_doc = json.loads(capsys.readouterr().out)
    assert hbm_doc["outcome"] == "failed"
    assert hbm_doc["payload"]["passed"] is False
    assert any(not item["fits"] for item in hbm_doc["payload"]["hbm_checks"])

    collision_plan = _write_plan(tmp_path / "collision", same_params_collision=True)
    rc_col = kernel_run(["jit", "--plan", str(collision_plan), "--dry-run", "--json"])
    assert rc_col == int(ExitCode.DOMAIN_GATE_3)
    col_doc = json.loads(capsys.readouterr().out)
    assert col_doc["outcome"] == "failed"
    assert col_doc["payload"]["passed"] is False
    assert len(col_doc["payload"]["symbol_collisions"]) == 1


@pytest.mark.tier0
def test_kernel_jit_cli_probe_capabilities_reports_fail_closed_without_sdk(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`mindie kernel jit --probe-capabilities --json` fails closed cleanly when launcher/SDK is unavailable."""
    out_path = tmp_path / "probe.json"
    missing_so = tmp_path / "missing_launcher.so"
    rc = kernel_run(["jit", "--probe-capabilities", "--launcher-so", str(missing_so), "--out", str(out_path), "--json"])
    assert rc == int(ExitCode.DOMAIN_GATE_3)
    doc = json.loads(capsys.readouterr().out)
    assert doc["outcome"] == "failed"
    payload = doc["payload"]
    assert payload["schema"] == "mindie.jit-capability-probe/1"
    assert payload["runtime_available"] is False
    assert payload["graph_hot_swap_supported"] is False
    assert out_path.is_file()


@pytest.mark.tier0
def test_kernel_jit_cli_dry_run_rejects_retained_baseline_hbm_overflow_r37(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R37 CLI gate: A/B/C/A with reuse_resident_baseline=True rejects C when A+B+C exceeds HBM budget."""
    src = tmp_path / "kernel.asc"
    abi = tmp_path / "abi.json"
    src.write_text("// clean-room asc\n", encoding="utf-8", newline="\n")
    abi.write_bytes(KERNEL_CODEC.dumps(ABI))
    four_mib = 4 * 1024 * 1024
    ten_mib = 10 * 1024 * 1024
    base_used = 64 * 1024
    gpool = 64 * 1024
    shadow = 32 * 1024
    cap_tmp = 32 * 1024
    plan = JitSessionPlan(
        session_id="cli-r37-retained",
        sku="Ascend950DT_9582",
        worker_id="worker-cli-r37",
        device_id=0,
        role=Role.MAIN,
        phase="decode",
        region="gemm_epilogue",
        bucket=96,
        hbm_budget_bytes=ten_mib,
        cache_root=str(tmp_path / "cache"),
        sdk="cann-9.3.0",
        candidates=(
            JitCandidateSpec("A", "mix_epilogue", "gemm_v1", (("BM", "64"),), str(src), str(abi), "Ascend950DT_9582", is_mix=True, estimated_hbm_bytes=four_mib, workspace_bytes=0),
            JitCandidateSpec("B", "mix_epilogue", "gemm_v1", (("BM", "128"),), str(src), str(abi), "Ascend950DT_9582", is_mix=True, estimated_hbm_bytes=four_mib, workspace_bytes=0),
            JitCandidateSpec("C", "mix_epilogue", "gemm_v1", (("BM", "256"),), str(src), str(abi), "Ascend950DT_9582", is_mix=True, estimated_hbm_bytes=four_mib, workspace_bytes=0),
        ),
        sequence=("A", "B", "C", "A"),
        baseline_hbm_used_bytes=base_used,
        graph_pool_bytes_per_gen=gpool,
        shadow_state_bytes=shadow,
        capture_temp_bytes=cap_tmp,
        reuse_resident_baseline=True,
    )
    plan_path = tmp_path / "jit_plan_r37.json"
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8", newline="\n")

    rc = kernel_run(["jit", "--plan", str(plan_path), "--dry-run", "--json"])
    assert rc == int(ExitCode.DOMAIN_GATE_3)
    doc = json.loads(capsys.readouterr().out)
    assert doc["outcome"] == "failed"
    payload = doc["payload"]
    assert payload["passed"] is False
    c_check = payload["hbm_checks"][2]
    assert c_check["candidate_id"] == "C"
    assert c_check["fits"] is False
    assert c_check["retained_resident_bytes"] == four_mib + gpool
    assert c_check["peak_bytes"] == base_used + 3 * (four_mib + gpool) + shadow + cap_tmp


@pytest.mark.tier0
def test_r2_24_kernel_jit_cli_dry_run_rejects_zero_or_unset_hbm_cost_fields(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R2-24: CLI dry-run rejects both unset (None) and zero production HBM cost fields fail-closed."""
    unset_plan = _write_plan(
        tmp_path / "unset",
        baseline_hbm_used_bytes=None,
        graph_pool_bytes_per_gen=None,
        shadow_state_bytes=None,
        capture_temp_bytes=None,
    )
    rc_unset = kernel_run(["jit", "--plan", str(unset_plan), "--dry-run", "--json"])
    assert rc_unset == int(ExitCode.DOMAIN_GATE_3)
    doc_unset = json.loads(capsys.readouterr().out)
    assert doc_unset["payload"]["passed"] is False
    assert len(doc_unset["payload"]["cost_estimate_errors"]) == 4

    zero_plan = _write_plan(
        tmp_path / "zero",
        cand_a_hbm=0,
        baseline_hbm_used_bytes=0,
        graph_pool_bytes_per_gen=0,
        shadow_state_bytes=0,
        capture_temp_bytes=0,
    )
    rc_zero = kernel_run(["jit", "--plan", str(zero_plan), "--dry-run", "--json"])
    assert rc_zero == int(ExitCode.DOMAIN_GATE_3)
    doc_zero = json.loads(capsys.readouterr().out)
    assert doc_zero["payload"]["passed"] is False
    assert len(doc_zero["payload"]["cost_estimate_errors"]) == 5
