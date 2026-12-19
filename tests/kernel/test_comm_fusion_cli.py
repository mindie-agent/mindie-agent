# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CLI tests for `mindie kernel comm-fusion` (schema, offline capability probe, dry-run, overlap verification)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.cli.kernel import parser as kernel_parser
from mindie_agent.cli.kernel_requests import resolve_comm_fusion_request
from mindie_agent.cli.main import main
from mindie_agent.contracts.comm_fusion import (
    CommFusionPlan,
    DeviceTimeInterval,
    FabricBackend,
    TokenRouteAssignment,
    TransferDirection,
    dumps_comm_fusion_plan,
    dumps_overlap_trace_intervals,
)
from mindie_agent.core.outcome import ExitCode


def test_kernel_comm_fusion_cli_schema_probe_dry_run_and_overlap(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Positive CLI flows: --schema, --probe-capabilities --offline, --plan --dry-run, and --verify-overlap."""
    assert main(["kernel", "comm-fusion", "--schema"]) == 0
    schema_doc = json.loads(capsys.readouterr().out)
    assert schema_doc["command"] == "mindie-agent kernel comm-fusion"

    # 1. Offline capability probe on exact canonical SKU Ascend950DT_9582.
    rc = main(["kernel", "comm-fusion", "--probe-capabilities", "--offline", "--sku", "Ascend950DT_9582", "--json"])
    assert rc == 0
    probe_env = json.loads(capsys.readouterr().out)
    assert probe_env["is_error"] is False
    caps = probe_env["payload"]["capabilities"]
    by_backend = {c["backend"]: c for c in caps}
    assert by_backend["UBMEM"]["hardware_supported"] is True
    assert by_backend["URMA"]["hardware_supported"] is True
    assert by_backend["HCOMM"]["hardware_supported"] is True
    assert by_backend["UBMEM"]["runtime_available"] is False

    # 2. Offline dry-run of an asymmetric 2-die plan (empty peer 1 -> 0).
    plan = CommFusionPlan(
        sku="Ascend950DT_9582",
        backend=FabricBackend.HCOMM,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=1,
        rank_map=(0, 1),
        expert_to_rank=(0, 0, 1, 1),
        assignments=(
            TokenRouteAssignment(src_rank=0, token_idx=0, expert_ids=(0, 1)),
            TokenRouteAssignment(src_rank=0, token_idx=1, expert_ids=(2, 3)),
        ),
        top_k=2,
        hidden_dim=1024,
        ffn_dim=512,
        dtype="bf16",
        low_bit_dtype="int8",
        phase="cold_dispatch",
        scale_packs_16b=0,
        slot_capacity_bytes=4096,
        credit_depth=2,
        reserved_control_slots=2,
    )
    plan_file = tmp_path / "comm_plan.json"
    plan_file.write_text(dumps_comm_fusion_plan(plan), encoding="utf-8")
    out_file = tmp_path / "dry_run_report.json"

    rc_dry = main(
        [
            "kernel",
            "comm-fusion",
            "--plan",
            str(plan_file),
            "--dry-run",
            "--sku",
            "Ascend950DT_9582",
            "--out",
            str(out_file),
            "--json",
        ]
    )
    assert rc_dry == 0
    dry_env = json.loads(capsys.readouterr().out)
    assert dry_env["payload"]["passed"] is True
    assert dry_env["payload"]["route_conservation"]["total_remote_wire_packets"] == 1
    assert dry_env["payload"]["handshake"]["is_asymmetric"] is True
    assert dry_env["payload"]["handshake"]["empty_peer_edges"] == [[1, 0]]
    assert out_file.is_file()

    # Verify read_only reflects --out presence consistently across read-only modes.
    kp = kernel_parser()
    req_ro = resolve_comm_fusion_request(
        kp.parse_args(["comm-fusion", "--probe-capabilities", "--offline", "--sku", "Ascend950DT_9582"])
    )
    req_rw = resolve_comm_fusion_request(
        kp.parse_args(
            ["comm-fusion", "--probe-capabilities", "--offline", "--sku", "Ascend950DT_9582", "--out", str(out_file)]
        )
    )
    assert req_ro.read_only is True
    assert req_rw.read_only is False

    # 3. Offline causal overlap verification: genuine overlap passes; serialized 0ns and regressed traces fail!
    genuine_trace = tmp_path / "genuine_overlap.json"
    genuine_trace.write_text(
        dumps_overlap_trace_intervals(
            rank=1,
            baseline_serial_us=2.4,
            overlapped_e2e_us=1.9,
            intervals=(
                DeviceTimeInterval("comm_0", 1, "comm", "npu:1:event_elapsed_ns", 0, 500, "c0"),
                DeviceTimeInterval("comp_0", 1, "compute", "npu:1:event_elapsed_ns", 500, 1200, "c0", ("comm_0",)),
                DeviceTimeInterval("comm_1", 1, "comm", "npu:1:event_elapsed_ns", 500, 1000, "c1"),
                DeviceTimeInterval("comp_1", 1, "compute", "npu:1:event_elapsed_ns", 1200, 1900, "c1", ("comm_1",)),
            ),
        ),
        encoding="utf-8",
    )
    rc_genuine = main(["kernel", "comm-fusion", "--verify-overlap", str(genuine_trace), "--json"])
    assert rc_genuine == 0
    gen_env = json.loads(capsys.readouterr().out)
    assert gen_env["payload"]["protocol_correct"] is True
    assert gen_env["payload"]["overlap_observed"] is True
    assert gen_env["payload"]["performance_regressed"] is False
    assert gen_env["payload"]["overlap_milestone_passed"] is True
    assert gen_env["payload"]["causal_intersection_ns"] == 500
    assert gen_env["payload"]["verdict"] == "genuine_overlap_with_e2e_gain"

    # R28: Serialized 0ns overlap trace is protocol-correct yet MUST FAIL the overlap milestone gate!
    zero_trace = tmp_path / "zero_overlap.json"
    zero_trace.write_text(
        dumps_overlap_trace_intervals(
            rank=1,
            baseline_serial_us=2.0,
            overlapped_e2e_us=2.0,
            intervals=(
                DeviceTimeInterval("comm_0", 1, "comm", "npu:1:event_elapsed_ns", 0, 1000, "c0"),
                DeviceTimeInterval("comp_0", 1, "compute", "npu:1:event_elapsed_ns", 1000, 2000, "c0", ("comm_0",)),
            ),
        ),
        encoding="utf-8",
    )
    rc_zero = main(["kernel", "comm-fusion", "--verify-overlap", str(zero_trace), "--json"])
    assert rc_zero == ExitCode.DOMAIN_GATE_3
    zero_env = json.loads(capsys.readouterr().out)
    assert zero_env["payload"]["protocol_correct"] is True
    assert zero_env["payload"]["overlap_observed"] is False
    assert zero_env["payload"]["overlap_milestone_passed"] is False
    assert zero_env["payload"]["zero_overlap"] is True
    assert zero_env["payload"]["causal_intersection_ns"] == 0
    assert zero_env["payload"]["verdict"] == "zero_overlap"

    # R28: Regressed overlap trace (100us -> 125us) MUST FAIL with explicit verdict='performance_regression'!
    reg_trace = tmp_path / "regressed_overlap.json"
    reg_trace.write_text(
        dumps_overlap_trace_intervals(
            rank=1,
            baseline_serial_us=100.0,
            overlapped_e2e_us=125.0,
            intervals=(
                DeviceTimeInterval("comm_0", 1, "comm", "npu:1:event_elapsed_ns", 0, 500, "c0"),
                DeviceTimeInterval("comp_0", 1, "compute", "npu:1:event_elapsed_ns", 500, 1200, "c0", ("comm_0",)),
                DeviceTimeInterval("comm_1", 1, "comm", "npu:1:event_elapsed_ns", 500, 1000, "c1"),
                DeviceTimeInterval("comp_1", 1, "compute", "npu:1:event_elapsed_ns", 1200, 1900, "c1", ("comm_1",)),
            ),
        ),
        encoding="utf-8",
    )
    rc_reg = main(["kernel", "comm-fusion", "--verify-overlap", str(reg_trace), "--json"])
    assert rc_reg == ExitCode.DOMAIN_GATE_3
    reg_env = json.loads(capsys.readouterr().out)
    assert reg_env["payload"]["protocol_correct"] is True
    assert reg_env["payload"]["overlap_observed"] is True
    assert reg_env["payload"]["performance_regressed"] is True
    assert reg_env["payload"]["overlap_milestone_passed"] is False
    assert reg_env["payload"]["verdict"] == "performance_regression"


def test_kernel_comm_fusion_cli_rejects_invalid_handshake_and_unavailable_fabric(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Negative CLI flows: reject family SKU alias, hardware-unsupported A3 UBMEM, capacity overflow, & causal bug."""
    # 1. Alias SKU rejected.
    rc_alias = main(["kernel", "comm-fusion", "--probe-capabilities", "--offline", "--sku", "A5", "--json"])
    assert rc_alias == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["is_error"] is True

    # 2. Invalid mode combination (--offline without --probe-capabilities, --dry-run without --plan).
    rc_bad_combo = main(["kernel", "comm-fusion", "--dry-run", "--json"])
    assert rc_bad_combo == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["is_error"] is True

    # 3. Hardware-unsupported UBMEM on Ascend910_9362 fails closed in --dry-run.
    base_plan = CommFusionPlan(
        sku="Ascend910_9362",
        backend=FabricBackend.UBMEM,
        direction=TransferDirection.UNIDIRECTIONAL,
        world_size=2,
        group_epoch=1,
        rank_map=(0, 1),
        expert_to_rank=(0, 0, 1, 1),
        assignments=(TokenRouteAssignment(src_rank=0, token_idx=0, expert_ids=(0, 2)),),
        top_k=2,
        hidden_dim=1024,
        ffn_dim=512,
        dtype="bf16",
        low_bit_dtype=None,
        phase="cold_dispatch",
        scale_packs_16b=0,
        slot_capacity_bytes=4096,
        credit_depth=2,
        reserved_control_slots=2,
    )
    bad_fabric_file = tmp_path / "bad_a3_ubmem.json"
    bad_fabric_file.write_text(dumps_comm_fusion_plan(base_plan), encoding="utf-8")
    rc_fab = main(["kernel", "comm-fusion", "--plan", str(bad_fabric_file), "--dry-run", "--json"])
    assert rc_fab == ExitCode.DOMAIN_GATE_3
    fab_env = json.loads(capsys.readouterr().out)
    assert fab_env["payload"]["passed"] is False
    assert any("backend_hardware_unsupported" in r for r in fab_env["payload"]["failure_reasons"])

    # 4. Capacity exceeded fails closed in --dry-run.
    tiny_cap_plan = replace(base_plan, sku="Ascend950DT_9582", backend=FabricBackend.HCOMM, slot_capacity_bytes=64)
    tiny_file = tmp_path / "tiny_cap.json"
    tiny_file.write_text(dumps_comm_fusion_plan(tiny_cap_plan), encoding="utf-8")
    rc_cap = main(["kernel", "comm-fusion", "--plan", str(tiny_file), "--dry-run", "--json"])
    assert rc_cap == ExitCode.DOMAIN_GATE_3
    cap_env = json.loads(capsys.readouterr().out)
    assert any("capacity_exceeded" in r for r in cap_env["payload"]["failure_reasons"])

    # 5. Causal violation trace fails CLI gate.
    bug_trace = tmp_path / "causal_violation.json"
    bug_trace.write_text(
        dumps_overlap_trace_intervals(
            rank=1,
            intervals=(
                DeviceTimeInterval("comm_0", 1, "comm", "npu:1:event_elapsed_ns", 0, 500, "c0"),
                DeviceTimeInterval("comp_0", 1, "compute", "npu:1:event_elapsed_ns", 250, 800, "c0", ("comm_0",)),
            ),
        ),
        encoding="utf-8",
    )
    rc_bug = main(["kernel", "comm-fusion", "--verify-overlap", str(bug_trace), "--json"])
    assert rc_bug == ExitCode.DOMAIN_GATE_3
    bug_env = json.loads(capsys.readouterr().out)
    assert bug_env["payload"]["verdict"] == "causal_violation"
    assert bug_env["payload"]["causal_violation_ns"] == 250

    # 6. --sku cannot be combined with --verify-overlap (rejected fail-closed at request validation).
    rc_sku_ovl = main(
        ["kernel", "comm-fusion", "--verify-overlap", str(bug_trace), "--sku", "Ascend950DT_9582", "--json"]
    )
    assert rc_sku_ovl == ExitCode.USAGE_ERROR
    sku_ovl_env = json.loads(capsys.readouterr().out)
    assert sku_ovl_env["is_error"] is True
    assert "--sku cannot be combined with --verify-overlap" in sku_ovl_env["message"]

    # 7. Contradicting --sku on --plan --dry-run is rejected fail-closed (never silently ignored).
    rc_sku_mismatch = main(
        [
            "kernel",
            "comm-fusion",
            "--plan",
            str(tiny_file),
            "--dry-run",
            "--sku",
            "Ascend910_9362",
            "--json",
        ]
    )
    assert rc_sku_mismatch == ExitCode.USAGE_ERROR
    sku_mm_env = json.loads(capsys.readouterr().out)
    assert sku_mm_env["is_error"] is True
    assert "contradicts plan.sku" in sku_mm_env["message"]
