# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Carry HCCL buffer sizes through the A5 model-step sharding and leaf path."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.api import compose_case
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import PortName
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
)
from mindie_agent.sim.ir.op_execution_contracts import EMPTY_OP_EXECUTION_CONTRACT
from mindie_agent.sim.prediction.frontend.mc2_fullmesh_calls import lower_fullmesh_logical
from mindie_agent.sim.prediction.frontend.moe_payloads import plain_dispatch_logical
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.prediction.values.uses import producer_input_values_logical
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(
    ("model", "options", "group_width", "axis"),
    [
        ("qwen3.5-27b", {"tp": 4, "sp": True, "language_model_only": True}, 4, "tp"),
        ("qwen3.5-27b", {"tp": 8, "sp": True, "language_model_only": True}, 8, "tp"),
        ("deepseek-v3.2", {"tp": 8, "ep": 8, "layers": 4, "quant": "fp8"}, 8, "tp"),
        ("qwen3-30b-a3b", {"dp": 2, "tp": 2, "ep": 4}, 2, "tp"),
        ("kimi-k2.5", {"tp": 8, "ep": 8, "layers": 4, "quant": "bf16", "language_model_only": True}, 8, "tp"),
        (
            "qwen3-32b",
            {"tp": 1, "dp": 4, "linear_sharding": LinearShardingPlan((("dense_mlp", 4),))},
            4,
            "local_tp",
        ),
    ],
)
def test_a5_model_step_counts_collective_buffers_and_wire_bytes(model, options, group_width, axis):
    case = compose_case(
        model, "Ascend950DT_9582",
        options={"admission_mode": _PROBE, "layers": 1, "prompt_tokens": 16, "output_tokens": 2, **options},
    )
    spine = CanonicalOriginSpine(case)
    step = StepRequest("decode", context=16, scope="model", admission_mode=_PROBE)
    env = spine.resolve_environment(step)
    invocation = spine.resolve_invocation(step, environment=env)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    receipt = spine.evaluate(plan, step.scope)
    evaluated = {kernel.occurrence_key: kernel for kernel in receipt.kernels}
    assert env.hardware.fabric.value.ranks_per_node == 8

    # Logit gathering is emitted by the frontend. SP and Local-TP gathers
    # here exchange activation rows, including any rank padding.
    collectives = [
        op for op in dict(plan.kernels_by_rank)[0]
        if op.spec.kind == "collective"
        and op.hccl_group.value.group_id.startswith(f"{axis}:")
        and op.occurrence_key[-1] != "logits_gather"
        and op.spec.collective in {"allgather", "reduce_scatter", "allreduce"}
    ]
    kinds = {op.spec.collective for op in collectives}
    if axis == "tp":
        assert {"allgather", "allreduce"} <= kinds
    else:
        assert {"allgather", "reduce_scatter"} <= kinds

    for op in collectives:
        kind = op.spec.collective
        group = op.hccl_group.value_or(None)
        assert group.ranks == tuple(range(group_width))
        assert group.transport == "HCCS"
        assert group.fabric_tier == "d2d_intra_node"
        local_in, = op.inputs
        local_out, = op.outputs
        if kind == "allgather":
            assert local_out.payload_bytes == group_width * local_in.payload_bytes
            expected_payload = local_in.payload_bytes
            expected_wire = (group_width - 1) * expected_payload
        elif kind == "reduce_scatter":
            assert local_in.payload_bytes == group_width * local_out.payload_bytes
            expected_payload = local_in.payload_bytes
            expected_wire = (group_width - 1) * local_out.payload_bytes
        else:
            assert local_in.payload_bytes == local_out.payload_bytes
            expected_payload = local_in.payload_bytes
            expected_wire = 2 * (group_width - 1) * (expected_payload // group_width)
        kernel = evaluated[op.occurrence_key]
        assert op.spec.payload_bytes == expected_payload
        assert kernel.link_bytes == expected_wire
        assert 0 <= kernel.l_star_us <= kernel.duration_us


def test_a3_quantized_ep_dispatch_publishes_the_expert_scale_port():
    case = compose_case(
        "qwen3-next-80b-a3b", "Ascend910B4",
        options={"admission_mode": _PROBE, "tp": 2, "dp": 2, "ep": 4, "layers": 1, "quant": "w8a8",
                 "prompt_tokens": 16, "output_tokens": 2, "moe_comm_mode": "alltoall"},
    )
    spine = CanonicalOriginSpine(case)
    step = StepRequest("decode", context=16, scope="model", admission_mode=_PROBE)
    env = spine.resolve_environment(step)
    invocation = spine.resolve_invocation(step, environment=env)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    receipt = spine.evaluate(plan, step.scope)
    evaluated = {kernel.occurrence_key: kernel for kernel in receipt.kernels}
    for _, ops in plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in ops}
        expert, = (op for op in ops if op.occurrence_key[-1].endswith(".expert_down.quantize"))
        assert expert.abi_binding.abi_id == "aclnnGroupedMatmulSwigluQuant"
        scale, = (port for port in expert.input_ports if port.port_name == "activation_scales")
        dispatch = by_id[scale.producer_op_id]
        assert dispatch.abi_binding.abi_id == "hcom_alltoall"
        assert scale.producer_port_name == "activation_scales"
        payload, received_scale = dispatch.output_ports
        assert (payload.port_name, received_scale.port_name) == ("output", "activation_scales")
        assert received_scale.dtype == scale.dtype == "fp32"
        assert received_scale.logical_shape == scale.logical_shape == payload.logical_shape[:1]
        assert evaluated[dispatch.occurrence_key].link_bytes > 0


def test_packed_dispatch_overlap_preserves_the_scale_value_through_reorder():
    case = compose_case("qwen3-next-80b-a3b", "Ascend910B4", options={"layers": 1, "admission_mode": _PROBE})
    layer, = case.model.layer_plans
    ops, tail, overlap, _, reorder = plain_dispatch_logical(
        prefix="s0.l0", plan=layer, stage=0, requests=(), deps=("s0.l0.pack.quantize",),
        mode="decode", tokens=4, latent=96, ep=4,
        collective_meta=(), dispatch_row_bytes=100, dispatch_exchange_bytes=300,
        dispatch_quant_meta=(("scale_dtype", "fp8_e8m0"), ("scale_group", 32), ("scale_pack", 2)),
        mask_meta=(), source_traffic=None,
        exchange_options={"ep_alltoall": True, "overlap": 0.25, "eplb": 1.0, "ranks_per_node": 8},
        exchange_factor=1.0, receive_rows=4, gate_row_cut=(3, 1), received_dtype="fp8_e4m3",
        received_row_bytes=100, needs_reorder=True, phys_local_experts=2,
    )
    main, late, receive = ops
    assert (tail, overlap) == (reorder, late.op_id)
    assert receive.data_deps == (main.op_id, late.op_id)
    assert (main.sharding.ep_alltoall_physical_row_start.value, main.sharding.ep_alltoall_physical_row_stop.value) == (0, 3)
    assert (late.sharding.ep_alltoall_physical_row_start.value, late.sharding.ep_alltoall_physical_row_stop.value) == (3, 4)
    assert main.sharding.ep_overlap_ratio.value == late.sharding.ep_overlap_ratio.value == 0.25
    outputs = {op.op_id: produced_values_logical(op) for op in ops}
    for values in outputs.values():
        scale, = (value for value in values if value["output"] == "activation_scales")
        assert scale["dtype"] == "fp8_e8m0"
        assert tuple(scale["logical_shape"]) == (4, 2, 2)
    scale_input, = (value for value in producer_input_values_logical(receive, outputs)
                    if value["output"] == "activation_scales")
    assert scale_input["producer"] == main.op_id


def test_unquantized_fullmesh_drops_plain_dispatch_scales():
    case = compose_case(
        "kimi-k2.5", "Ascend950DT_9582",
        options={"layers": 4, "tp": 8, "ep": 8, "quant": "bf16", "language_model_only": True, "admission_mode": _PROBE},
    )
    layer = next(layer for layer in case.model.layer_plans if layer.num_experts)
    prefix = f"s0.l{layer.index}"
    dispatch_ops, *_ = plain_dispatch_logical(
        prefix=prefix, plan=layer, stage=0, requests=(), deps=(prefix + ".pack",),
        mode="decode", tokens=4, latent=96, ep=8,
        collective_meta=(), dispatch_row_bytes=100, dispatch_exchange_bytes=700,
        dispatch_quant_meta=(("scale_dtype", "fp32"),), mask_meta=(), source_traffic=None,
        exchange_options={"ep_alltoall": True, "overlap": 0.0, "eplb": 1.0, "ranks_per_node": 8},
        exchange_factor=1.0, receive_rows=4, gate_row_cut=None, received_dtype="int8",
        received_row_bytes=100, needs_reorder=False, phys_local_experts=layer.num_experts // 8,
    )
    dispatch, = dispatch_ops
    assert any(out.name == "activation_scales" for out in dispatch.logical_outputs)
    pack, combine, unpack = (
        replace(dispatch, op_id=prefix + suffix, data_deps=(), control_deps=(),
                logical_outputs=dispatch.logical_outputs[:1],
                ports=EMPTY_OP_PORT_CONTRACT, quant=EMPTY_OP_QUANT_CONTRACT,
                sharding=EMPTY_OP_SHARDING_CONTRACT, execution=EMPTY_OP_EXECUTION_CONTRACT)
        for suffix in (".pack", ".combine", ".unpack")
    )
    rewritten = lower_fullmesh_logical(
        (pack, dispatch, combine, unpack), selected={"dispatch_quant": "none"},
        runtime=replace(case.runtime, moe_recipe="alltoall", kernels={}),
        prefix=prefix, tokens=4, top_k=layer.top_k, width=96, experts=layer.num_experts,
        ep=8, source_partitions=1, received_assignments=4.0, dtype="bf16",
    )
    native, = (op for op in rewritten if op.op_id == dispatch.op_id)
    assert all(out.name != "activation_scales" for out in native.logical_outputs)
    # Plain dispatch omits quantization scales but still emits the routing
    # metadata and per-assignment combine probabilities.
    assert {value["output"] for value in produced_values_logical(native)} == {
        "output", "assist_info_for_combine", "expert_token_nums", "ep_recv_counts", "expand_scales",
    }


def test_local_tp_logits_gemm_emits_sharded_tensor_outputs_contract():
    case = compose_case(
        "qwen3-32b", "Ascend950DT_9582",
        options={
            "admission_mode": _PROBE, "layers": 1, "tp": 1, "dp": 4, "quant": "bf16",
            "linear_sharding": LinearShardingPlan((("logits", 4),)),
        },
    )
    spine = CanonicalOriginSpine(case)
    step = StepRequest("decode", context=16, scope="model", admission_mode=_PROBE)
    invocation = spine.resolve_invocation(step)
    by_id = {op.op_id: op for op in invocation.logical_graph.nodes_by_rank[0][1]}
    gemm = by_id["logits:local_tp:gemm"]
    restore = by_id["logits"]
    expected_shape = (gemm.logical_outputs[0].shape[0], gemm.logical_outputs[0].shape[1])
    assert not gemm.ports.component_exit.present
    assert not gemm.ports.primary_output.present
    assert not gemm.ports.output_layout.present
    assert not gemm.ports.source_views
    assert len(gemm.ports.tensor_outputs) == 1
    assert gemm.ports.tensor_outputs[0].port == PortName("output")
    assert gemm.ports.tensor_outputs[0].shape.value == expected_shape
    assert tuple(produced_values_logical(gemm)[0]["logical_shape"]) == expected_shape
    assert restore.ports.component_exit.value is True
    assert restore.ports.tensor_outputs[0].port == PortName("logits")
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
