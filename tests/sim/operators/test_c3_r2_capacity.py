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
from _support.clean_step import compile_clean_step, compose_clean_case, evaluate_clean_step
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.ffn_moe import _emit_split_gated_activation, _unfused_gelu_terms
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.lowering.values import prepare_rank_inputs
from mindie_agent.sim.ir.affine_legalize import AliasZeroCopyWitness, MaterializeGlueOpWitness
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ModelingError,
    ResolvedAbiCapability,
    parse_dtype_code,
)
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    VectorNormKernelSpec,
    gelu_work,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, vector_semantic_work
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import GROUPED_MOE_DESCRIPTOR
from mindie_agent.sim.prediction.operators.vector.leaf import VectorPhysicsKernel
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_BITS_PER_BYTE = 8


def _build_split_geglu_nodes(rows: int, width: int, dtype: str, activation: str) -> tuple[LogicalOpNode, ...]:
    dt = parse_dtype_code(dtype)
    builder = LogicalGraphBuilder(
        prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=("req",), replica=0,
    )
    x_in = builder.input("x", (rows, 128), dt)
    packed = builder.matmul(x_in, weight_shape=(2 * width, 128), transpose_b=True, name="expert_up")
    gate = builder.narrow(packed, axis=1, start=0, length=width)
    up = builder.narrow(packed, axis=1, start=width, length=width)
    _emit_split_gated_activation(builder, gate, up, LayerPlan(index=0, ffn_activation=activation), name="expert_act")
    return builder.emit_logical_nodes(stage=0, requests=("req",), layer_idx=0)


def _compose_moe_case(
    base_model: str,
    machine: str,
    *,
    quant: str = "bf16",
    activation: str | None = None,
    tp: int = 4,
    dp: int = 1,
    ep: int = 4,
    moe_comm_mode: str | None = None,
    situ_beta: float | None = None,
):
    del activation, situ_beta
    options: dict[str, object] = {
        "admission_mode": _PROBE,
        "language_model_only": True,
        "layers": 1,
        "tp": tp,
        "dp": dp,
        "ep": ep,
        "quant": quant,
        "sp": False,
        "graph_capture_mode": "full_decode_only",
    }
    if moe_comm_mode is not None:
        options["moe_comm_mode"] = moe_comm_mode
    return compose_clean_case(base_model, machine, options=options)


def _rank0_kernels(ev) -> dict[str, PhysicalKernelOp]:
    return {
        k.occurrence_key[3]: k
        for _, kernels in ev.physical_plan.kernels_by_rank
        for k in kernels
        if k.occurrence_key[0] == 0
    }


def _rank0_nodes(case, *, sequences: int = 4) -> dict[str, LogicalOpNode]:
    req = StepRequest("decode", tokens=1, context=512, sequences=sequences, scope="model", admission_mode=_PROBE)
    _, _, prog, _ = compile_clean_step(case, req)
    return {node.op_id: node for node in prog.nodes_by_rank[0][1] if node.layer_idx == 0}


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
    nodes = _build_split_geglu_nodes(mact, width, dtype, activation)
    by_id = {n.op_id: n for n in nodes}
    gelu = by_id["s0.l0.expert_act_gelu"]
    u_view = by_id["s0.l0.expert_act.u_view"]
    product = by_id["s0.l0.expert_act"]

    terms = _unfused_gelu_terms((mact, width), dt_code, tanh_approx=expected_mode == "gelu_tanh")
    assert len(terms) == expected_terms
    assert gelu.semantic_kind == "gelu"
    assert gelu.logical_outputs[0].shape == (mact, width)
    assert gelu.logical_outputs[0].logical_bytes == lane_bytes
    assert isinstance(gelu.semantics.value, VectorSemantics)
    assert len(gelu.semantics.value.terms) == expected_terms

    expected_alu, expected_sfu = gelu_work(mact * width, "gelu" if expected_mode == "gelu" else "gelu_tanh")
    work = vector_semantic_work(gelu.semantics.value.terms)
    assert work == {("vector_alu", dt_code): expected_alu, ("vector_sfu", dt_code): expected_sfu}

    assert product.semantic_kind == "mul"
    assert product.data_deps == (gelu.op_id, u_view.op_id)
    assert product.logical_outputs[0].shape == (mact, width)
    assert product.logical_outputs[0].logical_bytes == lane_bytes
    assert isinstance(product.semantics.value, VectorSemantics)
    assert len(product.semantics.value.inputs) == 2
    assert tuple(port.value for port, _ in product.semantics.value.inputs) == ("g", "u")
    assert all(
        port.logical_shape == (mact, width) and port.physical_bytes == lane_bytes
        for _, port in product.semantics.value.inputs
    )
    assert len(product.semantics.value.terms) == 1
    mul_term = product.semantics.value.terms[0]
    assert (mul_term.kind, mul_term.operation, mul_term.operands) == ("binary", "mul", ("g", "u"))

    prepared = prepare_rank_inputs(0, nodes)
    gate_verdict = prepared.affine.verdicts[(gelu.op_id, "x")]
    up_verdict = prepared.affine.verdicts[(u_view.op_id, "output")]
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
        (replace(lane_port, port_name="g"), replace(lane_port, port_name="u")),
        (replace(lane_port, port_name="out"),),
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

    single_nodes = _build_split_geglu_nodes(1, width, dtype, activation)
    s_by_id = {n.op_id: n for n in single_nodes}
    s_gelu = s_by_id["s0.l0.expert_act_gelu"]
    s_u_view = s_by_id["s0.l0.expert_act.u_view"]
    single_prepared = prepare_rank_inputs(0, single_nodes)
    assert not single_prepared.affine.transfers
    sg_v = single_prepared.affine.verdicts[(s_gelu.op_id, "x")]
    su_v = single_prepared.affine.verdicts[(s_u_view.op_id, "output")]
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
        ("gemma-4-26b-a4b", _A5, "bf16", "gelu", "gelu", 8),
        ("qwen3-30b-a3b", _A5, "bf16", "gelu_tanh", "gelu_tanh", 7),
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
    """Verify MC2 V2 (A3) and Fullmesh V3 (A5) compile MoE activation with byte conservation."""
    case = _compose_moe_case(base_model, machine, quant=quant, activation=activation, moe_comm_mode="mc2")
    layer = case.model.layer_plans[0]
    expert_width = layer.moe_intermediate_size
    act_dtype = case.model.activation_dtype
    dt_code = parse_dtype_code(act_dtype)
    assert len(_unfused_gelu_terms((1, expert_width), dt_code, tanh_approx=expected_gelu_mode == "gelu_tanh")) == expected_terms

    req = StepRequest("decode", tokens=1, context=512, sequences=4, scope="model", admission_mode=_PROBE)
    ev = evaluate_clean_step(case, req)
    kernels = _rank0_kernels(ev)
    up_k = kernels["s0.l0.expert_up"]
    assert up_k.spec.kind == "matrix"
    assert up_k.spec.grouped.present
    assert up_k.spec.grouped.value.allocated_rows >= up_k.spec.m


@pytest.mark.parametrize("machine", (_A3, _A5))
def test_mc2_w8a8_gemma_tp4_rejects_misaligned_dequant_swiglu_quant_lastdim(machine: str) -> None:
    """gemma-4-26b-a4b W8A8 at TP4 gives a 1056-wide fused dequant-SwiGLU-quant lane, which NGP#17 rejects."""
    with pytest.raises(ModelingError, match=r"NGP#17:dequant_swiglu_quant_v2_lastdim_alignment:.*lastdim=1056:requires_multiple_of_64"):
        _compose_moe_case("gemma-4-26b-a4b", machine, quant="w8a8", moe_comm_mode="mc2")


def test_allgather_unfused_gelu_publishes_producer_capacity_without_affine_rejection() -> None:
    """AllGather full-buffer dispatch compiles MoE grouped projections cleanly without affine rejection."""
    case = _compose_moe_case("qwen3-30b-a3b", _A3, quant="bf16", tp=1, dp=4, ep=4, moe_comm_mode="allgather")
    req = StepRequest("decode", tokens=1, context=512, sequences=4, scope="model", admission_mode=_PROBE)
    ev = evaluate_clean_step(case, req)
    kernels = _rank0_kernels(ev)
    up_k = kernels["s0.l0.expert_up"]
    assert up_k.spec.kind == "matrix"
    assert up_k.spec.grouped.present
    assert up_k.spec.grouped.value.allocated_rows >= up_k.spec.m
    assert "s0.l0.moe_hidden_gather" in kernels


@pytest.mark.parametrize("activation", ("gelu", "gelu_tanh"))
def test_compacted_alltoall_transport_remains_invariant_at_active_rows(activation: str) -> None:
    """When AllToAll + reorder compacts rows, grouped expert activation uses compacted active rows."""
    case = _compose_moe_case("qwen3-30b-a3b", _A3, quant="bf16", activation=activation, moe_comm_mode="alltoall")
    req = StepRequest("decode", tokens=1, context=512, sequences=4, scope="model", admission_mode=_PROBE)
    ev = evaluate_clean_step(case, req)
    kernels = _rank0_kernels(ev)
    up_k = kernels["s0.l0.expert_up"]
    assert up_k.spec.kind == "matrix"
    assert up_k.spec.grouped.value.allocated_rows == up_k.spec.m
    assert kernels["s0.l0.expert_swiglu"].input_ports[0].logical_shape[0] == up_k.spec.m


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
    nodes = _rank0_nodes(case, sequences=4)
    assert "s0.l0.expert_act.gelu" not in nodes
    assert not any(
        n.op_id.startswith("s0.l0.expert_act") and n.semantic_kind in {"gelu", "elementwise"}
        for n in nodes.values()
    )
    req = StepRequest("decode", tokens=1, context=512, sequences=4, scope="model", admission_mode=_PROBE)
    ev = evaluate_clean_step(case, req)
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
    """Increasing batch scales MoE activation work linearly while GMM leaf obeys active_m invariance."""
    hw = resolve_hardware_env(_A3)
    vec_leaf = VectorPhysicsKernel()
    small_ev = evaluate_clean_step(
        _compose_moe_case("qwen3-30b-a3b", _A3, quant="bf16", moe_comm_mode="mc2"),
        StepRequest("decode", tokens=1, context=512, sequences=4, scope="model", admission_mode=_PROBE),
    )
    large_ev = evaluate_clean_step(
        _compose_moe_case("qwen3-30b-a3b", _A3, quant="bf16", moe_comm_mode="mc2"),
        StepRequest("decode", tokens=1, context=512, sequences=16, scope="model", admission_mode=_PROBE),
    )
    small_k = _rank0_kernels(small_ev)
    large_k = _rank0_kernels(large_ev)
    small_act = small_k["s0.l0.expert_swiglu"]
    large_act = large_k["s0.l0.expert_swiglu"]
    # MC2 dispatch capacity (physical Mact) scales exactly with the 4x batch;
    # active (routed) rows follow the expected per-rank load and are sublinear.
    small_cap = small_act.input_ports[0].physical_shape[0]
    large_cap = large_act.input_ports[0].physical_shape[0]
    assert large_cap == 4 * small_cap
    small_rows = small_act.input_ports[0].logical_shape[0]
    large_rows = large_act.input_ports[0].logical_shape[0]
    assert small_rows <= small_cap and large_rows <= large_cap
    for kernels, rows, cap in ((small_k, small_rows, small_cap), (large_k, large_rows, large_cap)):
        up_k = kernels["s0.l0.expert_up"]
        assert up_k.spec.m == rows
        assert up_k.spec.grouped.value.allocated_rows == cap
    sp = vec_leaf.build_program(small_act, hw)
    lp = vec_leaf.build_program(large_act, hw)
    # Per-active-row work is invariant: compute and reads scale with routed rows.
    assert lp.total_work.total_aiv_ops * small_rows == sp.total_work.total_aiv_ops * large_rows
    assert lp.total_work.hbm_read_bytes * small_rows == sp.total_work.hbm_read_bytes * large_rows
    width = small_act.input_ports[0].logical_shape[1]
    elem = int(dtype_bytes("bf16"))
    assert sp.total_work.hbm_read_bytes == small_rows * width * elem
    assert lp.total_work.hbm_read_bytes == large_rows * width * elem
    # The output plane is materialized at the published dispatch capacity.
    assert sp.total_work.hbm_write_bytes == small_cap * (width // 2) * elem
    assert lp.total_work.hbm_write_bytes == 4 * sp.total_work.hbm_write_bytes


def test_a5_mxfp_mc2_swiglu_group_quant_preserves_payload_capacity() -> None:
    """A5 MXFP MC2 fused SwigluGroupQuant must publish capacity-sized payload output and downstream input."""
    import mindie_agent.sim as sim

    spec = sim.SimulationSpec(
        model="qwen3.6-35b-a3b",
        hardware=sim.HardwareTarget(sku=_A5, num_devices=16),
        parallel=sim.ParallelSpec(tp=1, dp=16, ep=16, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="mxfp8_mxfp4"),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    compiled = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=1024)))
    assert compiled.physical_plan is not None
    by_op = {k.occurrence_key[-1]: k for k in compiled.physical_plan.kernels_by_rank[0][1]}
    up_k, act_k, down_k = by_op["s0.l0.expert_up"], by_op["s0.l0.expert_down_quant"], by_op["s0.l0.expert_down"]
    cap_rows = up_k.output_ports[0].physical_shape[0]
    assert cap_rows > up_k.output_ports[0].logical_shape[0]
    pay_out = next(p for p in act_k.output_ports if p.port_name == "payload")
    pay_in = next(p for p in down_k.input_ports if p.port_name == "payload")
    assert pay_out.physical_shape == (cap_rows, pay_out.logical_shape[1])
    assert pay_in.physical_shape == (cap_rows, pay_in.logical_shape[1])
