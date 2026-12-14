# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical dispatch capacity Mact propagation for unfused MoE activations."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api, target_graphs
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.lowering import _rank_inputs
from mindie_agent.sim.ir.affine_legalize import AliasZeroCopyWitness, MaterializeGlueOpWitness
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability, parse_dtype_code
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    VectorNormKernelSpec,
    gelu_work,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, vector_semantic_work
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.gated_activation import (
    resolve_unfused_gelu_mode,
    unfused_geglu_logical,
    uses_unfused_geglu,
)
from mindie_agent.sim.prediction.frontend.mc2_v2_calls import receive_capacity
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import GROUPED_MOE_DESCRIPTOR
from mindie_agent.sim.prediction.operators.vector.leaf import VectorPhysicsKernel
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_BITS_PER_BYTE = 8


def _packed_producer(op_id: str, rows: int, width: int, dtype: str) -> LogicalOpNode:
    dt = parse_dtype_code(dtype)
    shape = (rows, 2 * width)
    return LogicalOpNode(
        op_id=op_id,
        semantic_kind="grouped_gemm",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", shape, dt, round(rows * 2 * width * dtype_bytes(dtype))),),
        data_deps=(),
        control_deps=(),
        quant_role="grouped_gemm",
        input_producers=(),
        logical_attrs=LogicalOpAttributes(),
        stage=0,
        requests=("req",),
    )


def _compose_moe_case(
    base_model: str,
    machine: str,
    *,
    quant: str = "bf16",
    activation: str | None = None,
    tp: int = 4,
    ep: int = 4,
    moe_comm_mode: str | None = None,
    situ_beta: float | None = None,
):
    options: dict[str, object] = {
        "admission_mode": _PROBE,
        "language_model_only": True,
        "layers": 1,
        "tp": tp,
        "ep": ep,
        "quant": quant,
        "sp": False,
        "graph_capture_mode": "decode_only_graph_capture",
    }
    if moe_comm_mode is not None:
        options["moe_comm_mode"] = moe_comm_mode
    case = api.compose_case(base_model, machine, options=options)
    if activation is None:
        return case
    plans = tuple(
        replace(
            lp,
            ffn_activation=activation,
            activation_situ_beta=situ_beta if situ_beta is not None else lp.activation_situ_beta,
            activation_situ_linear_beta=(
                Slot.of(situ_beta) if situ_beta is not None else lp.activation_situ_linear_beta
            ),
        )
        for lp in case.model.layer_plans
    )
    custom_model = replace(case.model, layer_plans=plans)
    return api.compose_case(custom_model, machine, options=options)


def _rank0_kernels(ev) -> dict[str, PhysicalKernelOp]:
    return {
        k.occurrence_key[3]: k
        for _, kernels in ev.physical_plan.kernels_by_rank
        for k in kernels
        if k.occurrence_key[0] == 0
    }


def _rank0_nodes(case, *, sequences: int = 4) -> dict[str, LogicalOpNode]:
    graphs = target_graphs(case, phase="decode", tokens=1, sequences=sequences, context=512, scope="model")
    return {node.op_id: node for node in graphs[0] if node.layer_idx == 0}


@pytest.mark.parametrize("dtype", ("bf16", "fp16", "fp32"))
@pytest.mark.parametrize(
    ("activation", "expected_mode", "expected_terms"),
    (
        ("gelu", "gelu", 8),
        ("gelu_tanh", "gelu_tanh", 7),
        ("gelu_pytorch_tanh", "gelu_tanh", 7),
    ),
)
def test_unfused_geglu_storage_alias_offsets_dual_mul_and_dtype_byte_conservation(
    dtype: str, activation: str, expected_mode: str, expected_terms: int,
) -> None:
    """Assert gate/up storage aliasing, byte offsets, dual-input Mul, exact vs tanh GELU, and lane bytes."""
    mact, width = 32, 64
    elem_bytes = int(dtype_bytes(dtype))
    elem_bits = elem_bytes * _BITS_PER_BYTE
    lane_bytes = mact * width * elem_bytes
    dt_code = parse_dtype_code(dtype)
    packed = _packed_producer("s0.l0.expert_up", mact, width, dtype)
    gelu, product = unfused_geglu_logical(
        op_id="s0.l0.expert_act",
        deps=(packed.op_id,),
        rows=mact,
        width=width,
        stage=0,
        layer=0,
        requests=("req",),
        dtype=dtype,
        phase="decode",
        activation=activation,
    )

    assert resolve_unfused_gelu_mode(activation) == expected_mode
    assert gelu.semantic_kind == "gelu"
    assert gelu.execution.pointwise.activation.value == expected_mode
    assert gelu.execution.lowering.native_kind.value.value == "Gelu"
    assert gelu.logical_outputs[0].shape == (mact, width)
    assert gelu.logical_outputs[0].logical_bytes == lane_bytes
    assert isinstance(gelu.semantics.value, VectorSemantics)
    assert len(gelu.semantics.value.terms) == expected_terms

    expected_alu, expected_sfu = gelu_work(mact * width, "gelu" if expected_mode == "gelu" else "gelu_tanh")
    work = vector_semantic_work(gelu.semantics.value.terms)
    assert work == {("vector_alu", dt_code): expected_alu, ("vector_sfu", dt_code): expected_sfu}

    assert product.semantic_kind == "elementwise"
    assert product.execution.lowering.native_kind.value.value == "Mul"
    assert product.data_deps == (gelu.op_id, packed.op_id)
    assert product.logical_outputs[0].shape == (mact, width)
    assert product.logical_outputs[0].logical_bytes == lane_bytes
    assert isinstance(product.semantics.value, VectorSemantics)
    assert len(product.semantics.value.inputs) == 2
    assert tuple(port.value for port, _ in product.semantics.value.inputs) == ("x1", "x2")
    assert all(
        port.logical_shape == (mact, width) and port.physical_bytes == lane_bytes
        for _, port in product.semantics.value.inputs
    )
    assert len(product.semantics.value.terms) == 1
    mul_term = product.semantics.value.terms[0]
    assert (mul_term.kind, mul_term.operation, mul_term.operands) == ("binary", "mul", ("x1", "x2"))

    assert gelu.ports.affine_realizations[0].port_name == "x"
    assert gelu.ports.affine_realizations[0].shared_temporary == "s0.l0.expert_act.gate"
    assert product.ports.affine_realizations[0].port_name == "x2"
    assert product.ports.affine_realizations[0].shared_temporary == "s0.l0.expert_act.up"

    prepared = _rank_inputs(0, (packed, gelu, product))
    gate_verdict = prepared.affine.verdicts[(gelu.op_id, "x")]
    up_verdict = prepared.affine.verdicts[(product.op_id, "x2")]
    assert isinstance(gate_verdict, MaterializeGlueOpWitness)
    assert isinstance(up_verdict, MaterializeGlueOpWitness)
    gate_t = gate_verdict.before_stages[0]
    up_t = up_verdict.before_stages[0]
    assert gate_t.source.alloc_id == up_t.source.alloc_id
    assert (gate_t.kind, gate_t.source.offset_bits, gate_t.source.shape) == ("Slice", 0, (mact, width))
    assert (up_t.kind, up_t.source.offset_bits, up_t.source.shape) == ("Slice", width * elem_bits, (mact, width))
    assert gate_t.source.strides_bits == (2 * width * elem_bits, elem_bits)
    assert up_t.source.strides_bits == (2 * width * elem_bits, elem_bits)
    assert gate_t.destination.payload_bytes == lane_bytes
    assert up_t.destination.payload_bytes == lane_bytes

    # Verify per-lane byte conservation in VectorPhysicsKernel under bound dtype over Mact rows.
    hw = resolve_hardware_env(_A5)
    vec_leaf = VectorPhysicsKernel()
    lane_port = TensorPortContract("x", "ND", dt_code, (mact, width), (mact, width), lane_bytes, lane_bytes)
    gelu_op = PhysicalKernelOp(
        (0, 0, 0, gelu.op_id), (gelu.op_id,), "gelu",
        ResolvedAbiCapability("aclnnGelu", cann_symbols.Gelu, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT),
        (lane_port,), (replace(lane_port, port_name="gelu"),),
        VectorNormKernelSpec(
            variant="pointwise_activation", rows=mact, width=width, input_dtype=dt_code, output_dtype=dt_code,
            gelu=Slot.of("gelu" if expected_mode == "gelu" else "gelu_tanh"),
            vector_terms=Slot.of(gelu.semantics.value),
        ),
        0, EMPTY_SLOT, 0, "eager", (), (),
    )
    gelu_prog = vec_leaf.build_program(gelu_op, hw)
    assert gelu_prog.total_work.hbm_read_bytes == lane_bytes
    assert gelu_prog.total_work.hbm_write_bytes == lane_bytes
    assert gelu_prog.total_work.total_aiv_ops == expected_alu + expected_sfu

    mul_op = PhysicalKernelOp(
        (0, 0, 0, product.op_id), (product.op_id,), "elementwise",
        ResolvedAbiCapability("aclnnMul", cann_symbols.Mul, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT),
        (replace(lane_port, port_name="x1"), replace(lane_port, port_name="x2")),
        (replace(lane_port, port_name="output"),),
        VectorNormKernelSpec(
            variant="pointwise_alu", rows=mact, width=width, input_dtype=dt_code, output_dtype=dt_code,
            vector_terms=Slot.of(product.semantics.value),
        ),
        0, EMPTY_SLOT, 0, "eager", (), (),
    )
    mul_prog = vec_leaf.build_program(mul_op, hw)
    assert mul_prog.total_work.hbm_read_bytes == 2 * lane_bytes
    assert mul_prog.total_work.hbm_write_bytes == lane_bytes
    assert mul_prog.total_work.total_aiv_ops == mact * width

    single_packed = _packed_producer("s0.l0.expert_up_1", 1, width, dtype)
    s_gelu, s_product = unfused_geglu_logical(
        op_id="s0.l0.expert_act_1",
        deps=(single_packed.op_id,),
        rows=1,
        width=width,
        stage=0,
        layer=0,
        requests=("req",),
        dtype=dtype,
        phase="decode",
        activation=activation,
    )
    single_prepared = _rank_inputs(0, (single_packed, s_gelu, s_product))
    assert not single_prepared.affine.transfers
    sg_v = single_prepared.affine.verdicts[(s_gelu.op_id, "x")]
    su_v = single_prepared.affine.verdicts[(s_product.op_id, "x2")]
    assert isinstance(sg_v, AliasZeroCopyWitness)
    assert isinstance(su_v, AliasZeroCopyWitness)
    assert sg_v.layout.alloc_id == su_v.layout.alloc_id
    assert sg_v.layout.offset_bits == 0
    assert su_v.layout.offset_bits == width * elem_bits
    assert sg_v.layout.payload_bytes == width * elem_bytes
    assert su_v.layout.payload_bytes == width * elem_bytes


@pytest.mark.parametrize(
    ("base_model", "machine", "quant", "activation", "expected_gelu_mode", "expected_terms"),
    (
        ("gemma-4-26b-a4b", _A3, "bf16", "gelu", "gelu", 8),
        ("qwen3-30b-a3b", _A3, "bf16", "gelu_tanh", "gelu_tanh", 7),
        ("gemma-4-26b-a4b", _A3, "w8a8", "gelu_pytorch_tanh", "gelu_tanh", 7),
        ("gemma-4-26b-a4b", _A5, "bf16", "gelu", "gelu", 8),
        ("qwen3-30b-a3b", _A5, "bf16", "gelu_tanh", "gelu_tanh", 7),
        ("gemma-4-26b-a4b", _A5, "w8a8", "gelu", "gelu", 8),
        ("gemma-4-26b-a4b", _A5, "mxfp8", "gelu_pytorch_tanh", "gelu_tanh", 7),
    ),
)
def test_mc2_unfused_gelu_propagates_mact_and_conserves_lane_bytes(
    base_model: str,
    machine: str,
    quant: str,
    activation: str,
    expected_gelu_mode: str,
    expected_terms: int,
) -> None:
    """Verify MC2 V2 (A3) and Fullmesh V3 (A5) propagate Mact to unfused GELU+Mul with byte conservation."""
    case = _compose_moe_case(base_model, machine, quant=quant, activation=activation)
    layer = case.model.layer_plans[0]
    assert uses_unfused_geglu(layer)
    expected_mact = receive_capacity(0, 1, ep=4, experts=layer.num_experts, top_k=layer.top_k)
    expert_width = layer.moe_intermediate_size
    act_dtype = case.model.activation_dtype
    elem_bytes = int(dtype_bytes(act_dtype))
    elem_bits = elem_bytes * _BITS_PER_BYTE
    lane_bytes = expected_mact * expert_width * elem_bytes

    nodes = _rank0_nodes(case, sequences=4)
    up_node = nodes["s0.l0.expert_up"]
    gelu_node = nodes["s0.l0.expert_act.gelu"]
    mul_node = nodes["s0.l0.expert_act"]
    active_m = up_node.execution.matrix.value.matrix_shape.value[0]
    assert expected_mact > active_m
    assert up_node.logical_outputs[0].shape == (expected_mact, 2 * expert_width)
    assert gelu_node.logical_outputs[0].shape == (expected_mact, expert_width)
    assert mul_node.logical_outputs[0].shape == (expected_mact, expert_width)
    assert gelu_node.execution.pointwise.activation.value == expected_gelu_mode
    assert isinstance(gelu_node.semantics.value, VectorSemantics)
    assert len(gelu_node.semantics.value.terms) == expected_terms

    prepared = _rank_inputs(0, tuple(nodes.values()))
    gate_v = prepared.affine.verdicts[(gelu_node.op_id, "x")]
    up_v = prepared.affine.verdicts[(mul_node.op_id, "x2")]
    assert isinstance(gate_v, MaterializeGlueOpWitness)
    assert isinstance(up_v, MaterializeGlueOpWitness)
    assert gate_v.before_stages[0].source.alloc_id == up_v.before_stages[0].source.alloc_id
    assert gate_v.before_stages[0].source.offset_bits == 0
    assert up_v.before_stages[0].source.offset_bits == expert_width * elem_bits
    assert gate_v.before_stages[0].destination.payload_bytes == lane_bytes
    assert up_v.before_stages[0].destination.payload_bytes == lane_bytes

    req = StepRequest("decode", 4, 512, 1, scope="model", admission_mode=_PROBE)
    ev = api.evaluate_step(case, req)
    kernels = _rank0_kernels(ev)
    hw = resolve_hardware_env(machine)
    vec_leaf = VectorPhysicsKernel()

    gate_slice_k = kernels["s0.l0.expert_act.gelu.affine.before.x.0"]
    up_slice_k = kernels["s0.l0.expert_act.affine.before.x2.0"]
    gelu_k = kernels["s0.l0.expert_act.gelu"]
    mul_k = kernels["s0.l0.expert_act"]
    up_k = kernels["s0.l0.expert_up"]

    assert up_k.spec.kind == "matrix"
    assert up_k.spec.m == active_m
    assert up_k.spec.grouped.value.allocated_rows == expected_mact
    assert gate_slice_k.output_ports[0].logical_shape == (expected_mact, expert_width)
    assert gate_slice_k.output_ports[0].physical_bytes == lane_bytes
    assert up_slice_k.output_ports[0].logical_shape == (expected_mact, expert_width)
    assert up_slice_k.output_ports[0].physical_bytes == lane_bytes

    assert gelu_k.abi_binding.aclnn_symbol == cann_symbols.Gelu
    assert gelu_k.spec.kind == "vector_norm"
    assert gelu_k.spec.vector_terms.present
    assert len(gelu_k.spec.vector_terms.value.terms) == expected_terms
    assert gelu_k.input_ports[0].logical_shape == (expected_mact, expert_width)
    assert gelu_k.output_ports[0].logical_shape == (expected_mact, expert_width)
    assert gelu_k.input_ports[0].physical_bytes == lane_bytes
    assert gelu_k.output_ports[0].physical_bytes == lane_bytes
    gelu_prog = vec_leaf.build_program(gelu_k, hw)
    assert gelu_prog.total_work.hbm_read_bytes == lane_bytes
    assert gelu_prog.total_work.hbm_write_bytes == lane_bytes
    exp_alu, exp_sfu = gelu_work(expected_mact * expert_width, "gelu" if expected_gelu_mode == "gelu" else "gelu_tanh")
    assert gelu_prog.total_work.total_aiv_ops == exp_alu + exp_sfu

    assert mul_k.abi_binding.aclnn_symbol == cann_symbols.Mul
    assert len(mul_k.input_ports) == 2
    assert all(
        p.logical_shape == (expected_mact, expert_width) and p.physical_bytes == lane_bytes
        for p in mul_k.input_ports
    )
    assert mul_k.output_ports[0].logical_shape == (expected_mact, expert_width)
    assert mul_k.output_ports[0].physical_bytes == lane_bytes
    mul_prog = vec_leaf.build_program(mul_k, hw)
    assert mul_prog.total_work.hbm_read_bytes == 2 * lane_bytes
    assert mul_prog.total_work.hbm_write_bytes == lane_bytes
    assert mul_prog.total_work.total_aiv_ops == expected_mact * expert_width


def test_allgather_unfused_gelu_publishes_producer_capacity_without_affine_rejection() -> None:
    """AllGather full-buffer dispatch retains T*K rows and legalizes both gate/up slices cleanly."""
    case = _compose_moe_case("gemma-4-26b-a4b", _A3, quant="bf16", activation="gelu", moe_comm_mode="allgather")
    layer = case.model.layer_plans[0]
    expected_mact = 4 * layer.top_k
    expert_width = layer.moe_intermediate_size
    lane_bytes = expected_mact * expert_width * int(dtype_bytes("bf16"))

    req = StepRequest("decode", 4, 512, 1, scope="model", admission_mode=_PROBE)
    ev = api.evaluate_step(case, req)
    kernels = _rank0_kernels(ev)
    up_k = kernels["s0.l0.expert_up"]
    gelu_k = kernels["s0.l0.expert_act.gelu"]
    mul_k = kernels["s0.l0.expert_act"]

    assert up_k.spec.kind == "matrix"
    assert up_k.spec.m < expected_mact
    assert up_k.spec.grouped.value.allocated_rows == expected_mact
    assert gelu_k.input_ports[0].logical_shape == (expected_mact, expert_width)
    assert gelu_k.output_ports[0].physical_bytes == lane_bytes
    assert mul_k.output_ports[0].logical_shape == (expected_mact, expert_width)
    assert mul_k.output_ports[0].physical_bytes == lane_bytes


@pytest.mark.parametrize("activation", ("gelu", "gelu_tanh"))
def test_compacted_alltoall_transport_remains_invariant_at_active_rows(activation: str) -> None:
    """When AllToAll + reorder compacts rows, unfused GELU+Mul uses compacted rows, not MC2 capacity."""
    case = _compose_moe_case("gemma-4-26b-a4b", _A3, quant="bf16", activation=activation, moe_comm_mode="alltoall")
    layer = case.model.layer_plans[0]
    mc2_cap = receive_capacity(0, 1, ep=4, experts=layer.num_experts, top_k=layer.top_k)
    nodes = _rank0_nodes(case, sequences=4)
    up_node = nodes["s0.l0.expert_up"]
    gelu_node = nodes["s0.l0.expert_act.gelu"]
    mul_node = nodes["s0.l0.expert_act"]
    compacted_rows = up_node.execution.matrix.value.matrix_shape.value[0]

    assert compacted_rows < mc2_cap
    assert up_node.logical_outputs[0].shape == (compacted_rows, 2 * layer.moe_intermediate_size)
    assert gelu_node.logical_outputs[0].shape == (compacted_rows, layer.moe_intermediate_size)
    assert mul_node.logical_outputs[0].shape == (compacted_rows, layer.moe_intermediate_size)

    req = StepRequest("decode", 4, 512, 1, scope="model", admission_mode=_PROBE)
    ev = api.evaluate_step(case, req)
    kernels = _rank0_kernels(ev)
    assert kernels["s0.l0.expert_act.gelu"].input_ports[0].logical_shape[0] == compacted_rows
    assert kernels["s0.l0.expert_act"].output_ports[0].logical_shape[0] == compacted_rows


@pytest.mark.parametrize(
    ("machine", "quant", "activation", "situ_beta"),
    (
        (_A3, "bf16", "silu", None),
        (_A3, "w8a8", "silu", None),
        (_A5, "bf16", "silu", None),
        (_A5, "w8a8", "silu", None),
        (_A5, "mxfp8", "silu", None),
        (_A5, "mxfp4", "situ", 1.0),
    ),
)
def test_fused_swiglu_and_quantized_situ_never_append_standalone_elementwise_ops(
    machine: str, quant: str, activation: str, situ_beta: float | None,
) -> None:
    """Fused SwiGLU and fused quantized SiTU paths never emit standalone unfused GELU/Mul ops."""
    case = _compose_moe_case("qwen3-30b-a3b", machine, quant=quant, activation=activation, situ_beta=situ_beta)
    layer = case.model.layer_plans[0]
    assert not uses_unfused_geglu(layer)
    nodes = _rank0_nodes(case, sequences=4)
    assert "s0.l0.expert_act.gelu" not in nodes
    assert not any(
        n.op_id.startswith("s0.l0.expert_act") and n.semantic_kind in {"gelu", "elementwise"}
        for n in nodes.values()
    )
    req = StepRequest("decode", 4, 512, 1, scope="model", admission_mode=_PROBE)
    ev = api.evaluate_step(case, req)
    kernels = _rank0_kernels(ev)
    assert "s0.l0.expert_act.gelu" not in kernels
    assert not any(
        k.occurrence_key[3].startswith("s0.l0.expert_act")
        and k.abi_binding.aclnn_symbol in {cann_symbols.Gelu, cann_symbols.Mul}
        for k in kernels.values()
    )


@pytest.mark.parametrize("sku", (_A3, _A5))
def test_gmm_bills_zero_extra_work_on_empty_padded_capacity_rows(sku: str) -> None:
    """GMM compute, weights, and active expert blocks stay strictly invariant across empty capacity tails."""
    hw = resolve_hardware_env(sku)
    group_rows = (3, 0, 2, 0, 1, 0, 0, 0)
    active_m = sum(group_rows)
    n_up, k_hidden = 1408, 2816
    abi = ResolvedAbiCapability(
        "grouped_gemm", cann_symbols.GroupedMatmulV4, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
    )

    def _run_gmm(allocated_rows: int):
        spec = MatrixKernelSpec(
            variant="grouped_gemm",
            m=active_m,
            n=n_up,
            k=k_hidden,
            dtype_a=DTypeCode.BF16,
            dtype_b=DTypeCode.BF16,
            compute_dtype=DTypeCode.BF16,
            output_dtype=DTypeCode.BF16,
            padded_m=allocated_rows,
            grouped=Slot.of(
                GroupedMatrixParams(
                    group_rows=group_rows,
                    allocated_rows=allocated_rows,
                    group_list_type="cumsum",
                    group_list=(3, 3, 5, 5, 6, 6, 6, 6),
                ),
            ),
        )
        op = PhysicalKernelOp(
            (0, 0, 0, f"gmm_{allocated_rows}"),
            ("gmm",),
            "grouped_moe",
            abi,
            (),
            (),
            spec,
            0,
            EMPTY_SLOT,
            0,
            "eager",
            (),
            (),
        )
        return GROUPED_MOE_DESCRIPTOR.kernel.build_program(op, hw)

    compact_prog = _run_gmm(active_m)
    padded_prog = _run_gmm(64)

    assert compact_prog.total_work.aic_flops == padded_prog.total_work.aic_flops
    assert compact_prog.total_work.total_aiv_ops == padded_prog.total_work.total_aiv_ops
    assert compact_prog.total_work.hbm_read_bytes == padded_prog.total_work.hbm_read_bytes
    assert compact_prog.total_work.hbm_write_bytes == padded_prog.total_work.hbm_write_bytes
    assert compact_prog.useful_flops == padded_prog.useful_flops
    assert padded_prog.emitted_ports[0].logical_shape == (active_m, n_up)
    assert padded_prog.emitted_ports[0].physical_shape == (64, n_up)
    assert padded_prog.total_work.hbm_write_bytes == active_m * n_up * int(dtype_bytes("bf16"))


def test_end_to_end_mc2_capacity_scales_unfused_act_but_not_gmm_work() -> None:
    """Increasing MC2 global_bs capacity scales unfused GELU+Mul linearly while GMM work stays constant."""
    req = StepRequest("decode", 4, 512, 1, scope="model", admission_mode=_PROBE)
    small_case = _compose_moe_case("gemma-4-26b-a4b", _A3, quant="bf16", activation="gelu")
    large_kernels = {
        **small_case.runtime.kernels,
        "native_moe_protocol": {"kind": "arch22_v2_caller", "global_bs": 16},
    }
    large_case = replace(
        small_case,
        runtime=replace(small_case.runtime, kernels=large_kernels),
    )
    small_ev = api.evaluate_step(small_case, req)
    large_ev = api.evaluate_step(large_case, req)
    small_k = _rank0_kernels(small_ev)
    large_k = _rank0_kernels(large_ev)
    hw = resolve_hardware_env(_A3)
    vec_leaf = VectorPhysicsKernel()

    small_mact = small_k["s0.l0.expert_act.gelu"].input_ports[0].logical_shape[0]
    large_mact = large_k["s0.l0.expert_act.gelu"].input_ports[0].logical_shape[0]
    assert large_mact == 4 * small_mact

    for op_name in ("s0.l0.expert_up", "s0.l0.expert_down"):
        sk, lk = small_k[op_name], large_k[op_name]
        assert sk.spec.kind == "matrix" and lk.spec.kind == "matrix"
        assert sk.spec.m == lk.spec.m
        assert lk.spec.grouped.value.allocated_rows == large_mact
        sp = GROUPED_MOE_DESCRIPTOR.kernel.build_program(sk, hw)
        lp = GROUPED_MOE_DESCRIPTOR.kernel.build_program(lk, hw)
        assert sp.total_work.aic_flops == lp.total_work.aic_flops
        assert sp.total_work.hbm_read_bytes == lp.total_work.hbm_read_bytes
        assert sp.total_work.hbm_write_bytes == lp.total_work.hbm_write_bytes

    for op_name in ("s0.l0.expert_act.gelu", "s0.l0.expert_act"):
        sp = vec_leaf.build_program(small_k[op_name], hw)
        lp = vec_leaf.build_program(large_k[op_name], hw)
        assert lp.total_work.total_aiv_ops == 4 * sp.total_work.total_aiv_ops
        assert lp.total_work.hbm_read_bytes == 4 * sp.total_work.hbm_read_bytes
        assert lp.total_work.hbm_write_bytes == 4 * sp.total_work.hbm_write_bytes
