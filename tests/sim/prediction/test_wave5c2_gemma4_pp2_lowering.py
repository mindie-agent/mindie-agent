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
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api, target_graphs, target_operators
from mindie_agent.sim.hub.lowering import _rank_inputs
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.affine_legalize import MaterializeGlueOpWitness
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.step import RankOps, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_A5 = "Ascend950DT_9582"
_A3 = "Ascend910_9362"


def _decode_ops(model: str, *, tp: int, ep: int = 1, layers: int = 1, sequences: int = 1,
                runtime_stack: str | None = None):
    case = api.compose_case(
        model, _A5,
        options={
            "admission_mode": _PROBE, "language_model_only": True, "runtime_stack": runtime_stack,
            "tp": tp, "ep": ep, "quant": "bf16", "layers": layers, "sp": False,
            "graph_capture_mode": "decode_only_graph_capture",
        },
    )
    graphs = target_graphs(case, phase="decode", tokens=1, sequences=sequences, context=512, scope="model")
    return graphs[0]


@pytest.mark.parametrize(("model", "ep", "activations"), [
    ("gemma-4-31b", 1, 1),
    ("gemma-4-26b-a4b", 4, 2),
])
def test_value_norm_gqa_and_sandwich_ffn(model, ep, activations):
    ops = _decode_ops(model, tp=4, ep=ep, layers=6)
    prepared = _rank_inputs(RankOps(0, ops))
    for layer in (0, 5):  # Sliding and full attention, including cloned V.
        motif = [op for op in ops if op.layer == layer]
        by_suffix = {op.op_id.removeprefix(f"s0.l{layer}."): op for op in motif}
        qkv = by_suffix["qkv"]
        expected = ["q_norm", "k_norm", "rope", "v_norm", "cache"]
        assert sorted(expected, key=lambda suffix: motif.index(by_suffix[suffix])) == expected
        for port_name, port in (("query", "q"), ("key", "k"), ("value", "v")):
            assert f"{port}_slice" not in by_suffix
            normalized = by_suffix[f"{port}_norm"]
            assert normalized.deps == (qkv.op_id,)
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
        assert rope.execution.lowering.kernel.value.value == "_triton_rope"
        assert rope.deps == (by_suffix["q_norm"].op_id, by_suffix["k_norm"].op_id)
        assert by_suffix["cache"].deps == (rope.op_id, by_suffix["v_norm"].op_id)
        residual = by_suffix["attention.residual"]
        assert residual.family == "add"
        assert residual.deps[0] == by_suffix["post_attn_norm"].op_id
        assert by_suffix["norm2"].deps == (residual.op_id,)
        assert by_suffix["layer_scalar"].deps == (by_suffix["ffn.residual"].op_id,)
        assert by_suffix["layer_scalar"].execution.lowering.native_kind.value.value == "Mul"
        assert Counter(op.family for op in motif)["gelu"] == activations
        assert sum(op.recipe == "geglu_product" for op in motif) == activations
        assert not {"geglu", "add_rmsnorm"}.intersection(op.family for op in motif)


def test_parallel_dense_and_experts_route_from_independent_norms():
    ops = _decode_ops("gemma-4-26b-a4b", tp=4, ep=4, sequences=4)
    by_suffix = {op.op_id.removeprefix("s0.l0."): op for op in ops if op.layer == 0}
    assert by_suffix["post_dense_norm"].deps == (by_suffix["shared.tp"].op_id,)
    for name in ("router_norm", "pre_experts_norm"):
        assert by_suffix[name].deps == (by_suffix["attention.residual"].op_id,)
    assert by_suffix["router"].deps == (by_suffix["router_dim_scale"].op_id,)
    assert by_suffix["router_dim_scale"].deps == (by_suffix["router_scalar"].op_id,)
    assert by_suffix["router_scalar"].deps == (by_suffix["router_norm"].op_id,)
    assert "moe_gating_topk" not in {op.recipe for op in by_suffix.values()}
    assert Counter(
        op.execution.lowering.kernel.value.value for op in by_suffix.values()
        if op.execution.lowering.kernel.present
    ) >= Counter({"ReduceSum": 2, "Fill": 3, "Cast": 3})
    dispatch = by_suffix["dispatch"]
    view, weights, ids = dispatch.deps
    assert (weights, ids) == (by_suffix["router_scale_weights"].op_id, by_suffix["router_ids_cast"].op_id)
    assert view == by_suffix["mc2_input_view"].op_id
    assert by_suffix["mc2_input_view"].deps == (by_suffix["pre_experts_norm"].op_id,)
    gather = by_suffix["mc2_tp_gather"]
    assert gather.family == "allgather"
    assert by_suffix["post_experts_norm"].deps == (gather.op_id,)
    assert by_suffix["join"].deps == (
        by_suffix["post_dense_norm"].op_id, by_suffix["post_experts_norm"].op_id,
    )
    assert by_suffix["post_ffn_norm"].deps == (by_suffix["join"].op_id,)


def test_parallel_dense_pre_ffn_norm_retains_its_checkpoint_binding():
    case = api.compose_case(
        "gemma-4-26b-a4b", _A5,
        options={"admission_mode": _PROBE, "language_model_only": True, "layers": 1, "tp": 4, "ep": 4,
                 "graph_capture_mode": "decode_only_graph_capture"},
    )
    invocation = CanonicalOriginSpine(case).resolve_invocation(StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE))
    norm, = (node for _, nodes in invocation.logical_graph.nodes_by_rank for node in nodes
             if node.op_id == "s0.l0.norm2")
    assert tuple(item.binding.consumer_role for item in norm.source_bindings) == ("pre_ffn_norm",)


@pytest.mark.parametrize("tp", [1, 8])
def test_layer_wide_qk_norm_reduces_only_fp32_statistics(tp):
    ops = _decode_ops("minimax-m2", tp=tp, ep=tp, runtime_stack="ideal-target")
    by_suffix = {op.op_id.removeprefix("s0.l0."): op for op in ops if op.layer == 0}
    local = by_suffix["qk_local_stats"]
    rope = by_suffix["rope"]
    assert local.execution.lowering.kernel.value.value == "_split_qkv_and_compute_local_qk_var_kernel"
    assert rope.execution.lowering.kernel.value.value == "_apply_global_rmsnorm_kernel"
    assert local.local_shape == (1, 2)
    assert local.dtype == "fp32"
    if tp == 1:
        assert "qk_stats_allreduce" not in by_suffix
        assert rope.deps == (local.op_id,)
    else:
        reduction = by_suffix["qk_stats_allreduce"]
        assert reduction.family == "allreduce"
        assert reduction.deps == (local.op_id,)
        assert reduction.local_shape == local.local_shape
        assert reduction.sharding.group_axis.value.value == "tp"
        assert reduction.link_bytes == 2 * (tp - 1) / tp * local.local_shape[-1] * dtype_bytes("fp32")
        assert rope.deps == (local.op_id, reduction.op_id)


def test_ordinary_per_head_qk_norm_keeps_its_existing_path():
    ops = _decode_ops("qwen3-32b", tp=4)
    assert not any(op.recipe.startswith("qk_stats_") for op in ops)
    assert not any(op.recipe == "qk_local_stats" for op in ops)


def test_pp2_plain_residual_keeps_single_conserved_boundary_transfer():
    case = api.compose_case(
        "qwen3-32b", _A3,
        options={"admission_mode": _PROBE, "pp": 2, "tp": 2, "quant": "bf16", "layers": 2, "sp": False,
                 "graph_capture_mode": "none"},
    )
    ops = target_operators(case, phase="decode", tokens=1, sequences=2, context=512, scope="model")
    send, = (op for op in ops if op.family == "pp_p2p")
    assert send.stage == 0
    assert send.sharding.destination_stage.value == 1
    assert send.link_bytes == 2 * case.model.hidden_size * dtype_bytes(send.dtype) / case.runtime.parallel.tp
    step = api.evaluate_step(case, StepRequest("decode", context=512, sequences=2, scope="model", admission_mode=_PROBE))
    assert step.span_ms > 0
