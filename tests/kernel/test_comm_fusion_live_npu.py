# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fast (<85s) live 2-Die Ascend NPU verification for Slice 07 Dual-Die Compute-Comm Fusion Protocol."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.contracts.comm_fusion import FabricBackend, ProtocolStage, TransferDirection
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.kernel.comm_fusion import require_backend_available
from mindie_agent.kernel.target_kit.comm_fusion_bench import (
    probe_local_fabric_capabilities,
    run_dual_die_comm_fusion_bench,
)
from mindie_agent.kernel.target_kit.direct_elf_harness import native_source_dir

_LIVE = os.environ.get("MINDIE_LIVE_NPU") == "1"


def _visible_die_count() -> int:
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or os.environ.get("MINDIE_ALLOWED_PHY_IDS") or ""
    if raw.strip():
        return len([tok for tok in raw.split(",") if tok.strip()])
    return 0


@pytest.mark.live_npu
@pytest.mark.skipif(
    not _LIVE or _visible_die_count() < 2,
    reason="Set MINDIE_LIVE_NPU=1 with >= 2 visible Ascend NPU dies (e.g. ASCEND_RT_VISIBLE_DEVICES=0,1)",
)
@pytest.mark.case_timeout(85)
def test_live_comm_fusion_2die_ub_bf16_sync_overlap_and_lowbit(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    """Real 2-Die a5-dev (2die_ub) probe + a5_comm_fusion.hpp compile check + BF16 sync -> overlap -> int8 cutover."""
    from tests.conftest import record_live_npu_case_evidence

    # 1. Verify clean-room native/a5_comm_fusion.hpp compiles on target host/device toolchain.
    cxx = shutil.which("bisheng") or shutil.which("g++") or shutil.which("clang++")
    assert cxx is not None, "expected bisheng, g++, or clang++ on live Ascend target"
    check_cpp = tmp_path / "check_comm_header.cpp"
    check_cpp.write_text(
        '#include "a5_comm_fusion.hpp"\n'
        "int main() {\n"
        "  mindie_kernel::comm_fusion::PeerChannelFsm<2U, 2U> ch{};\n"
        "  if (!ch.init(1ULL, 0U, 1U, mindie_kernel::comm_fusion::TransferDirection::kUnidirectional, 4096U, 0ULL)) return 1;\n"
        "  if (ch.complete_empty_peer(1ULL) != mindie_kernel::comm_fusion::ProtocolStatus::kOk) return 1;\n"
        "  return (ch.drain_control() == 1U && ch.drained_clean()) ? 0 : 1;\n"
        "}\n",
        encoding="utf-8",
        newline="\n",
    )
    comp = run_owned(
        ProcessSpec(
            (cxx, "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-I", str(native_source_dir()), str(check_cpp)),
            Deadline.from_timeout(20.0),
            cwd=tmp_path,
        )
    )
    assert comp.exit_code == 0, comp.stderr.decode("utf-8", errors="replace")

    # 2. Independent runtime capability probe (never conflate UBMEM/URMA/HCOMM).
    caps = probe_local_fabric_capabilities(offline=False)
    assert caps.visible_die_count >= 2
    assert caps.for_backend(FabricBackend.HCOMM).hardware_supported is True
    assert caps.for_backend(FabricBackend.HCOMM).runtime_available is True
    assert caps.recommended_first_slice_backend is not None
    # If UBMEM or URMA is absent in this container, require_backend_available must reject it fail-closed.
    for backend in (FabricBackend.UBMEM, FabricBackend.URMA):
        cap = caps.for_backend(backend)
        if not cap.runtime_available:
            with pytest.raises(ValueError):
                require_backend_available(caps, backend, require_dual_die=True)

    # 3. Vertical slice on real 2-Die HCOMM: unidirectional, BF16 sync -> BF16 overlap -> independent int8 cutover.
    prog = run_dual_die_comm_fusion_bench(
        sku=caps.sku,
        backend=FabricBackend.HCOMM,
        num_chunks=8,
        chunk_rows=2048,
        hidden_dim=4096,
        ffn_dim=8192,
        credit_depth=2,
        reserved_control_slots=2,
        low_bit_dtype="int8",
        warmup=2,
        iters=7,
        timeout_s=70,
    )
    assert prog.passed is True, f"progression failed: {prog.failure_reasons}"
    assert prog.direction is TransferDirection.UNIDIRECTIONAL
    assert prog.handshake.accepted is True
    assert prog.handshake.is_asymmetric is True
    assert prog.handshake.empty_peer_edges == ((1, 0),)
    assert len(prog.channel_audits) == 2
    assert all(a.drained_clean and a.memory_safe_to_deregister for a in prog.channel_audits)
    empty_audit = next(a for a in prog.channel_audits if (a.src, a.dst) == (1, 0))
    assert empty_audit.expected_packets == 0 and empty_audit.empty_peer_completed is True

    # Parity across BF16 and independent low-bit cutover.
    assert prog.numerical_parity_bf16_ok is True
    assert prog.numerical_parity_low_bit_ok is True

    # Sync baseline must honestly report zero overlap (strictly serial barrier between comm and compute).
    assert prog.sync_baseline_bf16.stage is ProtocolStage.SYNC_BASELINE
    assert prog.sync_baseline_bf16.full_group_drained is True
    assert prog.sync_baseline_bf16.slowest_rank_p95_us >= prog.sync_baseline_bf16.slowest_rank_p50_us > 0.0
    assert len(prog.sync_baseline_bf16.overlap_reports) == 2
    for rep in prog.sync_baseline_bf16.overlap_reports:
        assert rep.zero_overlap is True, f"serial sync baseline reported non-zero overlap: {rep}"
        assert rep.causal_intersection_ns == 0
        assert rep.causal_violation_ns == 0

    # Overlap enabled (BF16) and low-bit cutover (int8) strictly separated with verified causal overlap & no regression.
    assert prog.protocol_correct is True
    assert prog.causal_overlap_observed is True
    assert prog.performance_regressed is False
    assert prog.verdict == (
        "overlap_gain_verified" if prog.performance_improved else "overlap_verified_neutral_e2e"
    )
    assert prog.overlap_enabled_bf16 is not None
    assert prog.overlap_enabled_bf16.stage is ProtocolStage.OVERLAP_ENABLED
    assert prog.overlap_enabled_bf16.dtype == "bf16"
    assert prog.overlap_enabled_bf16.wire_protocol_active is True
    assert prog.overlap_enabled_bf16.full_group_drained is True
    assert len(prog.overlap_enabled_bf16.channel_audits) == 2
    assert all(a.drained_clean and a.memory_safe_to_deregister for a in prog.overlap_enabled_bf16.channel_audits)
    assert all(rep.causal_violation_ns == 0 for rep in prog.overlap_enabled_bf16.overlap_reports)
    assert any(rep.causal_intersection_ns > 0 for rep in prog.overlap_enabled_bf16.overlap_reports)
    assert prog.overlap_speedup_x is not None and prog.overlap_speedup_x >= 1.0

    assert prog.low_bit_cutover is not None
    assert prog.low_bit_cutover.stage is ProtocolStage.LOW_BIT_CUTOVER
    assert prog.low_bit_cutover.dtype == "int8"
    assert prog.low_bit_cutover.wire_transport_proxy is False
    assert prog.low_bit_cutover.wire_protocol_active is True
    assert prog.low_bit_cutover.full_group_drained is True
    assert len(prog.low_bit_channel_audits) == 2
    assert all(a.drained_clean and a.memory_safe_to_deregister for a in prog.low_bit_channel_audits)
    assert len(prog.low_bit_cutover.channel_audits) == 2
    assert all(rep.causal_violation_ns == 0 for rep in prog.low_bit_cutover.overlap_reports)
    assert any(rep.causal_intersection_ns > 0 for rep in prog.low_bit_cutover.overlap_reports)
    assert prog.low_bit_incremental_speedup_x is not None and prog.low_bit_incremental_speedup_x > 0.0
    assert prog.low_bit_vs_sync_speedup_x is not None and prog.low_bit_vs_sync_speedup_x > 0.0
    record_live_npu_case_evidence(request, execution_mode="eager", backend="hccl", cli_invoked=False)

    # Emit structured measured metrics for live-NPU audit log (sync vs overlap vs low-bit + causal intersection).
    ovl_r0, ovl_r1 = prog.overlap_enabled_bf16.overlap_reports
    lb_r0, lb_r1 = prog.low_bit_cutover.overlap_reports
    print(
        f"\n[comm-fusion-live] sku={prog.sku} topo={prog.topology} backend={prog.backend.value} "
        f"sync_bf16_p50={prog.sync_baseline_bf16.slowest_rank_p50_us:.1f}us "
        f"(p95={prog.sync_baseline_bf16.slowest_rank_p95_us:.1f}us) | "
        f"ovl_bf16_p50={prog.overlap_enabled_bf16.slowest_rank_p50_us:.1f}us "
        f"(p95={prog.overlap_enabled_bf16.slowest_rank_p95_us:.1f}us, "
        f"speedup={prog.overlap_speedup_x:.3f}x, "
        f"r0_inter={ovl_r0.causal_intersection_ns}ns/{ovl_r0.overlap_fraction_of_min:.2%}, "
        f"r1_inter={ovl_r1.causal_intersection_ns}ns/{ovl_r1.overlap_fraction_of_min:.2%}) | "
        f"lowbit_int8_p50={prog.low_bit_cutover.slowest_rank_p50_us:.1f}us "
        f"(p95={prog.low_bit_cutover.slowest_rank_p95_us:.1f}us, "
        f"inc_speedup={prog.low_bit_incremental_speedup_x:.3f}x, "
        f"r0_inter={lb_r0.causal_intersection_ns}ns, r1_inter={lb_r1.causal_intersection_ns}ns)"
    )


@pytest.mark.live_npu
@pytest.mark.skipif(
    not _LIVE or _visible_die_count() < 2,
    reason="Set MINDIE_LIVE_NPU=1 with >= 2 visible Ascend NPU dies (e.g. ASCEND_RT_VISIBLE_DEVICES=0,1)",
)
@pytest.mark.case_timeout(85)
def test_live_comm_fusion_cli_bench_2die(
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """R28/R32 live CLI execution: invoke real `mindie kernel comm-fusion --bench-2die` end-to-end."""
    from tests.conftest import record_live_npu_case_evidence

    out_report = tmp_path / "comm_fusion_cli_bench_2die.json"
    rc = cli_main(
        [
            "kernel",
            "comm-fusion",
            "--bench-2die",
            "--backend",
            "HCOMM",
            "--low-bit-dtype",
            "int8",
            "--num-chunks",
            "8",
            "--chunk-rows",
            "2048",
            "--hidden-dim",
            "4096",
            "--ffn-dim",
            "8192",
            "--credit-depth",
            "2",
            "--warmup",
            "2",
            "--iters",
            "5",
            "--timeout",
            "70",
            "--out",
            str(out_report),
            "--json",
        ]
    )
    raw_out = capsys.readouterr().out
    env = json.loads(raw_out)
    assert rc == 0, f"CLI --bench-2die failed (rc={rc}): {env}"
    assert env["is_error"] is False
    payload = env["payload"]
    assert payload["passed"] is True
    assert payload["protocol_correct"] is True
    assert payload["causal_overlap_observed"] is True
    assert payload["performance_regressed"] is False
    assert payload["verdict"] == (
        "overlap_gain_verified" if payload["performance_improved"] else "overlap_verified_neutral_e2e"
    )
    assert payload["overlap_speedup_x"] >= 1.0
    assert payload["numerical_parity_bf16_ok"] is True
    assert payload["numerical_parity_low_bit_ok"] is True
    assert len(payload["channel_audits"]) == 2
    assert all(a["drained_clean"] and a["memory_safe_to_deregister"] for a in payload["channel_audits"])
    assert len(payload["low_bit_channel_audits"]) == 2
    assert all(a["drained_clean"] and a["memory_safe_to_deregister"] for a in payload["low_bit_channel_audits"])
    assert payload["overlap_enabled_bf16"]["wire_protocol_active"] is True
    assert payload["low_bit_cutover"]["wire_protocol_active"] is True
    assert out_report.is_file()
    written = json.loads(out_report.read_text(encoding="utf-8"))
    assert written["passed"] is True
    assert written["causal_overlap_observed"] is True
    record_live_npu_case_evidence(request, execution_mode="eager", backend="hccl", cli_invoked=True)
