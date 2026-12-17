# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural regressions for independent QKV norms, expert branches, and PP."""

from collections import Counter

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.frontend.driver import (
    admit_and_compile_step,
    build_logical_graph,
    compile_logical_step,
)
from mindie_agent.sim.hub.lowering.types import node_link_bytes
from mindie_agent.sim.hub.lowering.values import prepare_rank_inputs
from mindie_agent.sim.ir.affine_legalize import MaterializeGlueOpWitness
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError, PortName
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import dtype_bytes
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

_A5 = "Ascend950DT_9582"
_A3 = "Ascend910_9362"


def _decode_step(model: str, *, tp: int, ep: int = 1, layers: int = 1, sequences: int = 1,
                 runtime_stack: str | None = None):
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=_A5, num_devices=max(tp, ep)),
        parallel=ParallelSpec(tp=tp, ep=ep, sp=False),
        env=RuntimeEnv(stack=runtime_stack if runtime_stack is not None else UNSET),
        opt=OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        expert=ExpertOverrides(layers=layers, language_model_only=True),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    return resolve_step(scenario, DecodeRequest(bs=sequences, ctx=512))


def _decode_ops(model: str, *, tp: int, ep: int = 1, layers: int = 1, sequences: int = 1,
                runtime_stack: str | None = None):
    built = build_logical_graph(_decode_step(
        model, tp=tp, ep=ep, layers=layers, sequences=sequences, runtime_stack=runtime_stack,
    ))
    return dict(built.nodes_by_rank)[0]


@pytest.mark.parametrize(("model", "ep", "activations"), [
    ("gemma-4-31b", 1, 1),
    ("gemma-4-26b-a4b", 4, 2),
])
def test_value_norm_gqa_and_sandwich_ffn(model, ep, activations):
    compiled = compile_logical_step(_decode_step(model, tp=4, ep=ep, layers=6))
    ops = dict(compiled.build_result.nodes_by_rank)[0]
    prepared = prepare_rank_inputs(0, ops)
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    kernels = {op.occurrence_key[-1]: op for op in dict(plan.kernels_by_rank)[0]}
    for layer in (0, 5):  # Sliding and full attention, including cloned V.
        motif = [op for op in ops if op.layer_idx == layer]
        by_suffix = {op.op_id.removeprefix(f"s0.l{layer}."): op for op in motif}
        qkv = by_suffix["qkv"]
        expected = ["q_norm", "k_norm", "rope", "v_norm", "kv_cache_store"]
        assert sorted(expected, key=lambda suffix: motif.index(by_suffix[suffix])) == expected
        for port_name, port in (("query", "q"), ("key", "k"), ("value", "v")):
            assert f"{port}_slice" not in by_suffix
            normalized = by_suffix[f"{port}_norm"]
            assert normalized.data_deps == (qkv.op_id,)
            assert len(normalized.ports.affine_realizations) == 1
            real = normalized.ports.affine_realizations[0]
            assert real.port_name == port_name
            assert real.intent == "slice"
            assert real.shared_temporary == f"s0.l{layer}.{port}_slice"
            verdict = prepared.affine.verdicts[normalized.op_id, port_name]
            assert isinstance(verdict, MaterializeGlueOpWitness)
            assert verdict.kind == "Slice"
            assert verdict.before_stages[0].aclnn_symbol == cann_symbols.Slice
            transfers = [
                transfer for transfer in prepared.affine.transfers.values()
                if transfer.consumer_op_id == normalized.op_id
            ]
            assert len(transfers) == 1
            assert transfers[0].kind == "Slice" and transfers[0].aclnn_symbol == cann_symbols.Slice
            assert transfers[0].source_auth.value.producer_op_id == qkv.op_id
        rope = by_suffix["rope"]
        assert rope.execution.lowering.native_kind.value.value == "_triton_rope"
        paired = kernels[rope.op_id]
        assert paired.abi_binding.aclnn_symbol == "_triton_rope"
        assert paired.abi_binding.device_kernel_expansion == ("_triton_rope",)
        query, key, coefficients, positions = paired.input_ports
        assert (query.port_name, key.port_name, coefficients.port_name, positions.port_name) == (
            "query", "key", "cos_sin_cache", "positions",
        )
        assert (query.producer_op_id, key.producer_op_id) == rope.data_deps
        assert [p.logical_shape for p in paired.output_ports] == [query.logical_shape, key.logical_shape]
        # Proportional RoPE zeroes the unused frequencies but still indexes
        # one full-width table row for each token, including the global layer.
        width = 256 if layer == 0 else 512
        assert rope.execution.attention.rotary_dim.value == query.logical_shape[-1] == key.logical_shape[-1] == width
        assert coefficients.logical_shape == (query.logical_shape[0], width)
        assert positions.dtype is DTypeCode.INT64 and positions.logical_shape == (query.logical_shape[0],)
        assert rope.data_deps == (by_suffix["q_norm"].op_id, by_suffix["k_norm"].op_id)
        assert by_suffix["kv_cache_store"].data_deps == (rope.op_id, by_suffix["v_norm"].op_id)
        residual = by_suffix["attn_residual_add"] if "attn_residual_add" in by_suffix else by_suffix["norm2.res_add"]
        assert residual.semantic_kind == "add"
        assert residual.data_deps[0] == by_suffix["post_attn_norm"].op_id
        assert by_suffix["norm2"].data_deps == (residual.op_id,)
        assert by_suffix["layer_scalar"].data_deps == (by_suffix["ffn_residual_add"].op_id,)
        assert by_suffix["layer_scalar"].execution.lowering.native_kind.value.value == "Mul"
        assert Counter(op.semantic_kind for op in motif)["gelu"] == activations
        assert sum(
            op.semantic_kind == "mul"
            and op.semantics.present
            and isinstance(op.semantics.value, VectorSemantics)
            and any(term.operation == "mul" for term in op.semantics.value.terms)
            and any(dep.endswith("_gelu") for dep in op.data_deps)
            for op in motif
        ) == activations
        assert not {"geglu", "add_rmsnorm"}.intersection(op.semantic_kind for op in motif)


def test_indexed_rotary_requires_per_token_positions_and_matching_head_widths() -> None:
    builder = LogicalGraphBuilder()
    q = builder.input("query", (2, 8, 256), DTypeCode.BF16)
    k = builder.input("key", (2, 4, 256), DTypeCode.BF16)
    positions = builder.input("position_ids", (2,), DTypeCode.INT64)
    wrong_axis = builder.input("wrong_axis", (1, 2), DTypeCode.INT64)
    wrong_head = builder.input("wrong_head", (2, 8, 128), DTypeCode.BF16)
    for key, ids in ((k, wrong_axis), (wrong_head, positions)):
        with pytest.raises(ModelingError, match="ssa_indexed_rotary_pair_geometry"):
            builder.rotary(q, key, rope_dim=128, extra_inputs=((PortName("positions"), ids),))
    assert not builder.nodes


def test_parallel_dense_and_experts_route_from_independent_norms():
    ops = _decode_ops("gemma-4-26b-a4b", tp=4, ep=4, sequences=4)
    by_suffix = {op.op_id.removeprefix("s0.l0."): op for op in ops if op.layer_idx == 0}
    assert by_suffix["post_dense_norm"].data_deps == (by_suffix["shared.allreduce"].op_id,)
    for name in ("router_norm", "pre_experts_norm"):
        assert by_suffix[name].data_deps == (by_suffix["attn_residual_add"].op_id,)
    assert by_suffix["router"].data_deps == (by_suffix["router_dim_scale"].op_id,)
    assert by_suffix["router_dim_scale"].data_deps == (by_suffix["router_scalar"].op_id,)
    assert by_suffix["router_scalar"].data_deps == (by_suffix["router_norm"].op_id,)
    assert "moe_gating_topk" not in by_suffix and "moe_gating_topk" not in {op.semantic_kind for op in by_suffix.values()}
    assert Counter(
        op.execution.lowering.native_kind.value.value for op in by_suffix.values()
        if op.execution.lowering.native_kind.present
    ) >= Counter({"ReduceSum": 2, "Fill": 3, "Cast": 3})
    dispatch = by_suffix["dispatch"]
    assert dispatch.data_deps == (by_suffix["moe_sp_input_view"].op_id, by_suffix["router_ids_cast"].op_id)
    combine = by_suffix["unpack"]
    assert combine.data_deps == (
        by_suffix["expert_down"].op_id, dispatch.op_id, by_suffix["router_ids_cast"].op_id,
        by_suffix["router_scale_weights"].op_id,
    )
    # Both MC2 calls consume the same (token, top-k) expert map. Dispatch
    # metadata alone cannot identify which weights the combine must apply.
    assert combine.input_producers[4][1:] == dispatch.input_producers[1][1:]
    assert combine.logical_inputs[4].shape == combine.logical_inputs[5].shape == (1, 8)
    assert combine.logical_inputs[4].dtype == dispatch.logical_inputs[1].dtype == DTypeCode.INT32
    assert combine.logical_inputs[5].dtype == DTypeCode.FP32
    assert by_suffix["moe_sp_input_view"].data_deps == (by_suffix["pre_experts_norm"].op_id,)
    gather = by_suffix["moe_sp_gather"]
    assert gather.semantic_kind == "allgather"
    assert by_suffix["post_experts_norm"].data_deps == (gather.op_id,)
    assert set(by_suffix["join"].data_deps) == {
        by_suffix["post_dense_norm"].op_id, by_suffix["post_experts_norm"].op_id,
    }
    assert len(by_suffix["join"].data_deps) == 2
    assert by_suffix["post_ffn_norm"].data_deps == (by_suffix["join"].op_id,)


def test_parallel_dense_pre_ffn_norm_retains_its_checkpoint_binding():
    spec = SimulationSpec(
        model="gemma-4-26b-a4b",
        hardware=HardwareTarget(sku=_A5, num_devices=4),
        parallel=ParallelSpec(tp=4, ep=4),
        opt=OptimizationSpec(graph_capture="full_decode_only"),
        expert=ExpertOverrides(layers=1, language_model_only=True),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=512)))
    norm, = (node for _, nodes in compiled.verified_program.graph.nodes_by_rank for node in nodes
             if node.op_id == "s0.l0.norm2")
    assert tuple(item.binding.consumer_role for item in norm.source_bindings) == ("pre_ffn_norm",)


@pytest.mark.parametrize("tp", [1, 8])
def test_layer_wide_qk_norm_reduces_only_fp32_statistics(tp):
    ops = _decode_ops("minimax-m2", tp=tp, ep=tp, runtime_stack="ideal-target")
    by_suffix = {op.op_id.removeprefix("s0.l0."): op for op in ops if op.layer_idx == 0}
    local = by_suffix["qk_local_stats"]
    rope = by_suffix["rope"]
    assert local.execution.lowering.kernel.value.value == "_split_qkv_and_compute_local_qk_var_kernel"
    assert rope.execution.lowering.kernel.value.value == "_apply_global_rmsnorm_kernel"
    assert local.logical_outputs[0].shape == (1, 2)
    assert local.logical_outputs[0].dtype == "fp32"
    if tp == 1:
        assert "qk_stats_allreduce" not in by_suffix
        assert rope.data_deps == (local.op_id,)
    else:
        reduction = by_suffix["qk_stats_allreduce"]
        assert reduction.semantic_kind == "allreduce"
        assert reduction.data_deps == (local.op_id,)
        assert reduction.logical_outputs[0].shape == local.logical_outputs[0].shape
        assert reduction.sharding.group_axis.value.value == "tp"
        assert node_link_bytes(reduction) == 2 * (tp - 1) / tp * local.logical_outputs[0].shape[-1] * dtype_bytes("fp32")
        assert rope.data_deps == (local.op_id, reduction.op_id)


def test_ordinary_per_head_qk_norm_keeps_its_existing_path():
    ops = _decode_ops("qwen3-32b", tp=4)
    assert not any(".qk_stats_" in op.op_id for op in ops)
    assert not any(op.op_id.endswith(".qk_local_stats") for op in ops)


def test_pp2_plain_residual_keeps_single_conserved_boundary_transfer():
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku=_A3, num_devices=4),
        parallel=ParallelSpec(pp=2, tp=2, sp=False),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=2, ctx=512)))
    case = compiled.build_result.deployment.as_case()
    ops = tuple(node for _, nodes in compiled.verified_program.graph.nodes_by_rank for node in nodes if node.semantic_kind != "barrier")
    send, = (op for op in ops if op.semantic_kind == "pp_p2p")
    assert send.stage == 0
    assert send.sharding.destination_stage.value == 1
    assert node_link_bytes(send) == 2 * case.model.hidden_size * dtype_bytes(send.logical_outputs[0].dtype) / case.runtime.parallel.tp
    assert compiled.evaluated_origin.value.summary.step_span_us > 0
