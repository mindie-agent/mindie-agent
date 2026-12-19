# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock parity tests for Wave I-3 multi-stream fork-join boundary alignment."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.transforms import insert_representations_logical
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
)

_A3, _A5 = "Ascend910_9382", "Ascend950DT_9582"
pytestmark = pytest.mark.tier0


def _compile(
    model: str, sku: str, options: dict[str, object], *, tokens: int = 4,
) -> tuple[Case, dict[str, LogicalOpNode], dict[str, PhysicalKernelOp]]:
    tp, dp, ep = options.get("tp", 1), options.get("dp", 1), options.get("ep", 1)
    assert isinstance(tp, int) and isinstance(dp, int) and isinstance(ep, int)
    pcp = options.get("pcp")
    dcp = options.get("dcp")
    layers = options.get("layers")
    quant = options.get("quant")
    kv_dtype = options.get("kv_cache_dtype")
    mso = options.get("multistream_overlap_shared_expert")
    stack_pin = options.get("stack_version")
    pcp_val = pcp if isinstance(pcp, int) else 1
    dcp_val = dcp if isinstance(dcp, int) else 1
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp * dp * pcp_val, ep, dcp_val, 1)),
        parallel=ParallelSpec(
            tp=tp,
            dp=dp,
            ep=ep,
            pcp=pcp if isinstance(pcp, int) else UNSET,
            dcp=dcp if isinstance(dcp, int) else UNSET,
        ),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin=stack_pin if isinstance(stack_pin, str) else UNSET),
        opt=OptimizationSpec(
            quant=quant if isinstance(quant, str) else UNSET,
            kv_cache_dtype=kv_dtype if isinstance(kv_dtype, str) else UNSET,
            multistream_shared_expert=mso if isinstance(mso, bool) else UNSET,
        ),
        expert=ExpertOverrides(layers=layers if isinstance(layers, int) else UNSET),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=tokens, ctx=1024))
    comp = compile_logical_step(step)
    comp.physical_plan.validate_executable_abis()
    receipt = comp.physical_plan.verify_work_conservation().value
    assert receipt.is_clean, receipt.violations
    ops = {node.op_id: node for _, rank_nodes in comp.verified_program.graph.nodes_by_rank for node in rank_nodes}
    ks = {k.occurrence_key[-1]: k for _, rank in comp.physical_plan.kernels_by_rank for k in rank}
    return comp.build_result.deployment.as_case(), ops, ks


@pytest.mark.case_timeout(45)
def test_window_mla_dsa_kv_stream_and_pcp_gating() -> None:
    _, ops, v41 = _compile("deepseek-v4.1-flash", _A3, {"layers": 4, "quant": "w8a8_dynamic", "tp": 1, "ep": 1, "dp": 1, "stack_version": "nightly"})
    assert not any(oid.endswith(".kv_a.quantize") for oid in ops)
    assert v41["s0.l0.kv_a"].stream_id != 0 and v41["s0.l0.kv_a"].stream_id == v41["s0.l0.kv_cache_store"].stream_id
    assert "s0.l0.q_a.quantize" in {e.event_id.split(":")[-1] for e in v41["s0.l0.kv_a"].stream_overlap.value.wait_events}
    assert v41["s0.l2.index_weights"].stream_id == v41["s0.l2.kv_a"].stream_id
    _, _, v4_pcp2 = _compile("deepseek-v4-flash", _A3, {"layers": 4, "quant": "w8a8_dynamic", "tp": 1, "ep": 1, "dp": 1, "pcp": 2, "stack_version": "nightly"})
    assert v4_pcp2["s0.l0.kv_a"].stream_id == 0 and v4_pcp2["s0.l2.compress_values"].stream_id == 0
    _, _, v4_pcp1 = _compile("deepseek-v4-flash", _A3, {"layers": 4, "quant": "w8a8_dynamic", "tp": 1, "ep": 1, "dp": 1, "stack_version": "nightly"})
    assert v4_pcp1["s0.l0.kv_a"].stream_id != 0 and v4_pcp1["s0.l2.index_compress_values"].stream_id == 0
    _, _, v41_pcp2 = _compile("deepseek-v4.1-flash", _A3, {"layers": 4, "quant": "w8a8_dynamic", "tp": 1, "ep": 1, "dp": 1, "pcp": 2, "stack_version": "nightly"})
    assert v41_pcp2["s0.l0.kv_a"].stream_id != 0
    _, _, v41_a5 = _compile("deepseek-v4.1-flash", _A5, {"layers": 4, "quant": "mxfp8_mxfp4", "kv_cache_dtype": "fp8_e4m3", "tp": 1, "ep": 8, "dp": 8, "stack_version": "nightly-main@a28bbccfd"})
    assert v41_a5["s0.l0.kv_a"].stream_id != 0


def test_kimi_k31_dcp_pack_indexer_aux_and_a5_quant_reuse() -> None:
    _, _, dcp = _compile("kimi-k3.1", _A3, {"layers": 5, "quant": "bf16", "tp": 4, "ep": 4, "dp": 1, "dcp": 4, "stack_version": "nightly"})
    assert dcp["s0.l3.dcp_query_pack"].stream_id == 0 and dcp["s0.l3.dcp_query_allgather"].stream_id != 0
    assert dcp["s0.l3.index_q"].stream_id not in {0, dcp["s0.l3.dcp_query_allgather"].stream_id}
    _, _, single = _compile("kimi-k3.1", _A3, {"layers": 5, "quant": "bf16", "tp": 4, "ep": 4, "dp": 1, "multistream_overlap_shared_expert": False, "stack_version": "nightly"})
    assert single["s0.l3.index_q"].stream_id == 0
    _, ops_a5, k_a5 = _compile("kimi-k3.1", _A5, {"layers": 5, "quant": "w4a8_mxfp", "kv_cache_dtype": "int8", "tp": 2, "ep": 2, "dp": 1, "dcp": 2, "stack_version": "nightly"})
    assert not any(oid.endswith((".index_q.quantize", ".index_q_quant")) for oid in ops_a5)
    assert k_a5["s0.l3.q_norm"].abi_binding.device_kernel_expansion == ("RmsNormDynamicMxQuant",)
    assert "s0.l3.q_norm" in {e.event_id.split(":")[-1] for e in k_a5["s0.l3.index_q"].stream_overlap.value.wait_events}
    query, index = k_a5["s0.l3.q_b"], k_a5["s0.l3.index_q"]
    assert query.stream_id != index.stream_id
    assert query.input_ports[:2] == index.input_ports[:2]
    payload, scales = query.input_ports[:2]
    assert payload.producer_op_id == scales.producer_op_id == k_a5["s0.l3.q_norm"].occurrence_key[-1]
    assert payload.dtype == DTypeCode.FP8_E4M3 and payload.logical_shape == (4, 1536)
    assert payload.scale_dtype == scales.dtype == DTypeCode.FP8_E8M0
    assert scales.physical_shape == (4, 1536 // 64, 2)
    assert scales.physical_bytes == payload.scale_bytes == 4 * 1536 // 32
    # The native routed-only checkpoint keeps both projections floating.
    _, _, native = _compile("kimi-k3.1", _A5, {
        "layers": 5, "tp": 2, "ep": 2, "dp": 1, "dcp": 2, "stack_version": "nightly",
    })
    assert native["s0.l3.q_norm"].abi_binding.device_kernel_expansion == ("RmsNorm",)
    for name in ("q_b", "index_q"):
        activation, weight = native[f"s0.l3.{name}"].input_ports
        assert activation.dtype == weight.dtype == DTypeCode.BF16
        assert activation.producer_op_id == native["s0.l3.q_norm"].occurrence_key[-1]


def test_draft_phase_clears_shared_stream() -> None:
    case, nodes, _ = _compile(
        "deepseek-v3.2",
        _A3,
        {
            "layers": 4,
            "quant": "w8a8_dynamic",
            "tp": 1,
            "ep": 1,
            "dp": 1,
            "multistream_overlap_shared_expert": True,
            "stack_version": "nightly",
        },
    )
    shared = next(node for node in nodes.values() if node.stream == "shared_stream")
    out, _ = insert_representations_logical(
        (shared, replace(shared, role="draft")), case.runtime, case.model.activation_dtype,
    )
    assert out[0].stream == "shared_stream" and out[1].stream == ""
