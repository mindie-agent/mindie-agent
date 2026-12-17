# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Targeted zero-mock B5 tests for independent capture mapping and VerifiedLogicalProgram self-consistency."""

from __future__ import annotations

from dataclasses import replace

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.frontend.driver import audit_post_lowering_capture
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.conservation import admit_logical_graph, derive_directed_port_edges
from tests.sim._support.clean_step import readmit_capture_projection

pytestmark = pytest.mark.tier0


def _superkernel_step() -> sim.ResolvedStep:
    spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=1, tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(
            quant="bf16",
            graph_capture="full_decode_only",
            npugraph_ex=True,
            enable_super_kernel=True,
            cudagraph_capture_sizes=(1, 2, 4, 8, 16, 32, 64),
            fused_mc2=0,
            force_eplb=True,
        ),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    return sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=3, ctx=256))


def test_b5_independent_superkernel_capture_and_readmission_parity() -> None:
    """SuperKernel capture executes without mutating admitted graph; projected declarations require re-admission."""
    compiled = admit_and_compile_step(_superkernel_step(), evaluate=False, kv_pool_num_blocks=64)
    before = compiled.verified_program
    before.verify_self_consistency()
    assert compiled.physical_plan.logical_graph_sha256 == before.graph.logical_graph_sha256
    assert any(op.family == "super_kernel" for _, ops in compiled.physical_plan.kernels_by_rank for op in ops)
    assert compiled.capture_audit.present
    assert compiled.capture_audit.value.captured_segment_count > 0

    # Explicit graph transform re-admits via original ledger + derived directed edges.
    after = readmit_capture_projection(compiled)
    assert after.graph != before.graph
    assert after.graph.graph_payload_sha256 == after.graph_payload_sha256
    rechecked = admit_logical_graph(
        after.graph,
        after.ledger,
        port_edges=derive_directed_port_edges(after.graph),
        materialized_boundary=True,
    )
    assert after.witness_sha256 == rechecked.witness_sha256
    assert after.witness_sha256 != before.witness_sha256


def test_b5_verified_program_rejects_tampering_and_stale_replace_copies() -> None:
    """VerifiedLogicalProgram rejects graph/payload/ledger/root mutations carrying stale tokens or witnesses."""
    compiled = admit_and_compile_step(_superkernel_step(), evaluate=False, kv_pool_num_blocks=64)
    before = compiled.verified_program
    after = readmit_capture_projection(compiled)

    # 1. Replace graph only -> stale graph_payload_sha256 rejected.
    with pytest.raises(ModelingError, match="verified_logical_program_payload_mismatch"):
        replace(before, graph=after.graph)

    # 2. Replace graph + spoof matching graph_payload_sha256 -> stale witness_sha256 rejected.
    with pytest.raises(ModelingError, match="verified_logical_program_witness_mismatch"):
        replace(before, graph=after.graph, graph_payload_sha256=after.graph.graph_payload_sha256)

    # 3. Replace ledger -> stale witness_sha256 rejected.
    tampered_ledger = replace(before.ledger, published_exits=())
    with pytest.raises(ModelingError, match="verified_logical_program_witness_mismatch"):
        replace(before, ledger=tampered_ledger)

    # 4. Replace admitted_root_keys with missing node -> rejected.
    with pytest.raises(ModelingError, match="verified_logical_program_root_key_missing"):
        replace(before, admitted_root_keys=((0, "nonexistent_tampered_root"),))

    # 5. Consumption boundary audit_post_lowering_capture invokes verify_self_consistency.
    object.__setattr__(before, "witness_sha256", "0" * 64)
    with pytest.raises(ModelingError, match="verified_logical_program_witness_mismatch"):
        audit_post_lowering_capture(
            capture_intent=compiled.build_result.capture_intent,
            verified_program=before,
            physical_plan=compiled.physical_plan,
            deployment=compiled.build_result.deployment,
            request_views=dict(compiled.build_result.request.requests_by_replica),
            env=compiled.environment,
        )
