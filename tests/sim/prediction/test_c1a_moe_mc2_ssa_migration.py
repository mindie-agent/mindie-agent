# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock SSA migration regressions for the 5 MoE/MC2 frontend modules."""

from __future__ import annotations

import inspect
from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.ops import comm_op, gemm_op, vector_op
from mindie_agent.sim.hub.lowering import _matrix_spec, _rank_inputs
from mindie_agent.sim.ir.affine_legalize import AliasZeroCopyWitness, MaterializeGlueOpWitness
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR, ExpertPlacementPolicy
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpExecutionContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.attnres_builders import attn_res_point
from mindie_agent.sim.prediction.frontend.gated_activation import unfused_geglu
from mindie_agent.sim.prediction.frontend.local_expert_reduce import (
    LOCAL_EXPERT_REDUCE,
    AllGatherExpertCaller,
)
from mindie_agent.sim.prediction.frontend.local_expert_reduce import (
    select as select_local_expert_reduce,
)
from mindie_agent.sim.prediction.frontend.mc2_fullmesh_calls import lower_fullmesh
from mindie_agent.sim.prediction.frontend.mc2_v2_calls import lower_v2
from mindie_agent.sim.prediction.frontend.moe_caller_plan import (
    AllGatherTokenPartition,
    bind_allgather_expert_inputs,
    restore_expert_tp_output,
)
from mindie_agent.sim.prediction.frontend.moe_payloads import plain_dispatch
from mindie_agent.sim.prediction.frontend.moe_transport_builders import (
    _MoeTokenPartition,
    split_ep_alltoall_down_overlap,
    split_ep_alltoall_up_overlap,
)
from mindie_agent.sim.prediction.frontend.moe_transport_config import AllGatherQuantization
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.public.sdk import compose_case, evaluate_step
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import RankOps, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"

pytestmark = pytest.mark.tier0


def _producer(op_id: str, shape: tuple[int, ...], dtype: str = "bf16"):
    return vector_op(
        op_id=op_id, deps=(), stage=0, layer=0, requests=("req",),
        elements=shape[0] * shape[-1], ops_per_element=0, dtype=dtype,
        family="elementwise", phase="decode", recipe="producer", shape=Slot.of(shape),
    )


@pytest.mark.parametrize(
    "quant,expected_in,expected_out,expected_native",
    [
        (AllGatherQuantization("int8", "fp32", group=4096, pack=1), (16,), (64,), "DynamicQuant"),
        (AllGatherQuantization("fp8_e4m3", "fp8_e8m0", group=32, pack=2), (16, 64, 2), (64, 64, 2), "DynamicMxQuant"),
        (AllGatherQuantization("fp8_e4m3", "fp32", group=128, pack=1), (16, 32), (64, 32), "DynamicQuant"),
    ],
)
def test_allgather_token_partition_propagates_1d_2d_3d_scales_via_ssa(
    quant: AllGatherQuantization,
    expected_in: tuple[int, ...],
    expected_out: tuple[int, ...],
    expected_native: str,
) -> None:
    part = AllGatherTokenPartition(
        full_rows=12, local_rows=64, tp=4, axis="ep", group_size=4, rows_per_rank=16,
        input_quant=quant,
    )
    ops = part.prepare(
        prefix="s0.l0", input_id="s0.l0.norm", logits_id="s0.l0.router",
        width=4096, experts=64, stage=0, layer=0, requests=("req",),
        phase="decode", dtype="bf16", logits_dtype="fp32",
    )
    by_id = {op.op_id: op for op in ops}
    quant_op = by_id["s0.l0.moe_input_quant"]
    scale_gather = by_id["s0.l0.moe_scale_gather"]
    hidden_gather = by_id["s0.l0.moe_hidden_gather"]
    assert quant_op.execution.lowering.native_kind.value.value == expected_native
    assert scale_gather.ports.input_shape.value == expected_in
    assert scale_gather.ports.output_shape.value == expected_out
    assert scale_gather.local_shape == expected_out
    assert scale_gather.ports.input_bindings.value[0].port == PortName("activation_scales")
    assert hidden_gather.ports.input_bindings.value[0].port == PortName("payload")
    assert hidden_gather.ports.input_shape.value == (16, 4096)
    assert hidden_gather.ports.output_shape.value == (64, 4096)

    fin_ops = part.finalize(
        prefix="s0.l0", source="s0.l0.expert_out", width=4096,
        stage=0, layer=0, requests=("req",), phase="decode", dtype="bf16",
    )
    scatter, trim = fin_ops
    assert scatter.ports.input_shape.value == (64, 4096)
    assert scatter.ports.output_shape.value == (16, 4096)
    assert trim.ports.output_shape.value == (12, 4096)
    assert len(trim.ports.affine_realizations) == 1
    assert trim.ports.affine_realizations[0].intent == "auto"


def test_moe_token_partition_affine_dense_copy_and_zero_copy_trim() -> None:
    part = _MoeTokenPartition(full_rows=3, local_rows=2, tp=2, gather_output_materialization="per_rank_copy", padding="right_to_tp")
    in_prod = _producer("s0.l0.norm", (3, 16))
    logits_prod = _producer("s0.l0.router", (3, 8), "fp32")
    prep = part.prepare(
        prefix="s0.l0", input_id=in_prod.op_id, logits_id=logits_prod.op_id,
        width=16, experts=8, stage=0, layer=0, requests=("req",),
        phase="decode", dtype="bf16", logits_dtype="fp32",
    )
    by_id = {op.op_id: op for op in prep}
    assert by_id["s0.l0.mc2_input_pad"].ports.input_shape.value == (3, 16)
    assert by_id["s0.l0.mc2_input_pad"].ports.output_shape.value == (4, 16)
    assert by_id["s0.l0.mc2_input_view"].ports.output_shape.value == (2, 16)
    assert len(by_id["s0.l0.mc2_input_view"].ports.affine_realizations) == 1

    shard = _producer("s0.l0.combine", (2, 16))
    fin = part.finalize(
        prefix="s0.l0", source=shard.op_id, width=16, stage=0, layer=0,
        requests=("req",), phase="decode", dtype="bf16",
    )
    copy_ops = [op for op in fin if "gather_copy" in op.op_id]
    assert len(copy_ops) == 2
    assert all(not op.execution.lowering.native_kind.present for op in copy_ops)
    assert all(op.family == "view" and op.ports.materialized == Slot.of(False) for op in copy_ops)
    assert all(op.hbm_bytes == 0.0 and op.mte2_bytes == 0.0 and op.mte3_bytes == 0.0 for op in copy_ops)
    assert all(op.ports.affine_realizations[0].intent == "dense_copy" for op in copy_ops)
    prepared = _rank_inputs(RankOps(0, (shard, *fin)))
    transfers = tuple(prepared.affine.transfers.values())
    assert tuple(t.kind for t in transfers) == ("TensorMove", "TensorMove")
    assert tuple(t.source.offset_bits for t in transfers) == (0, 512)
    assert all(op.op_id not in prepared.executable_edges for op in copy_ops)
    assert all(transfer_id in prepared.executable_edges for transfer_id in prepared.affine.transfers)
    assert fin[-1].op_id == "s0.l0.mc2_output_trim"
    assert fin[-1].ports.output_shape.value == (3, 16)

    view_part = _MoeTokenPartition(full_rows=3, local_rows=2, tp=2, gather_output_materialization="view", padding="right_to_tp")
    view_fin = view_part.finalize(
        prefix="s0.l0", source=shard.op_id, width=16, stage=0, layer=0,
        requests=("req",), phase="decode", dtype="bf16",
    )
    assert len(view_fin[-1].ports.affine_realizations) == 1
    view_prepared = _rank_inputs(RankOps(0, (shard, *view_fin)))
    assert not view_prepared.affine.transfers


def test_ep_alltoall_up_and_down_overlap_derive_shapes_via_ssa() -> None:
    case = compose_case("glm-5.3-flash", _A5, options={"layers": 4, "tp": 2, "ep": 2, "admission_mode": _PROBE})
    quant = case.model.quant.value
    up = gemm_op(
        op_id="s0.l1.expert_up", deps=("s0.l1.dispatch",), stage=0, layer=1, requests=("req",),
        m=8, n=128, k=64, quant=quant, category="routed_expert", phase="decode",
    )
    up_parts, last_up = split_ep_alltoall_up_overlap(
        up, {"ep_alltoall": True, "overlap": 0.25}, dispatch_overlap_id="s0.l1.dispatch_overlap",
        row_cut=(6, 2),
    )
    mat_up = [op for op in up_parts if op.family != "tensor_view"]
    assert [op.local_shape for op in mat_up] == [(6, 128, 64), (2, 128, 64)]
    assert [op.semantic_shape for op in mat_up] == [(6, 128, 64), (2, 128, 64)]
    assert [op.padded_shape[0] for op in mat_up] == [16, 16]
    assert [_matrix_spec(op, op.dtype, EMPTY_SLOT, op.family).padded_m for op in mat_up] == [16, 16]
    assert last_up == "s0.l1.expert_up_overlap"

    down = gemm_op(
        op_id="s0.l1.expert_down", deps=("s0.l1.expert_act",), stage=0, layer=1, requests=("req",),
        m=8, n=64, k=128, quant=quant, category="routed_expert", phase="decode",
    )
    down_parts, first_id, second_id = split_ep_alltoall_down_overlap(
        down, {"ep_alltoall": True, "overlap": 0.25, "ep": 4},
    )
    assert (first_id, second_id) == ("s0.l1.expert_down", "s0.l1.expert_down_overlap")
    assert down_parts[0].local_shape[1] + down_parts[1].local_shape[1] == 64
    assert all(op.local_shape == op.semantic_shape == op.launch_shape for op in down_parts)
    assert [op.padded_shape[0] for op in down_parts] == [16, 16]
    assert [_matrix_spec(op, op.dtype, EMPTY_SLOT, op.family).padded_m for op in down_parts] == [16, 16]


def test_mc2_fullmesh_and_v2_preserve_dispatch_combine_and_capacity_ports() -> None:
    case = compose_case(
        "glm-5.3-flash", _A5,
        options={"layers": 4, "tp": 4, "ep": 4, "quant": "bf16", "admission_mode": _PROBE},
    )
    layer = next(plan for plan in case.model.layer_plans if plan.num_experts)
    prefix = f"s0.l{layer.index}"
    dispatch_ops, *_ = plain_dispatch(
        prefix=prefix, plan=layer, stage=0, requests=(), deps=(prefix + ".pack",),
        mode="decode", tokens=4, latent=64, ep=4,
        collective_meta=(), dispatch_row_bytes=128, dispatch_exchange_bytes=384,
        dispatch_quant_meta=(), mask_meta=(), source_traffic=None,
        exchange_options={"ep_alltoall": False, "overlap": 0.0, "eplb": 1.0, "ranks_per_node": 4},
        exchange_factor=1.0, receive_rows=6, gate_row_cut=None, received_dtype="bf16",
        received_row_bytes=128, needs_reorder=False, phys_local_experts=layer.num_experts // 4,
    )
    (dispatch,) = dispatch_ops
    pack = replace(
        dispatch, op_id=prefix + ".pack", deps=(), returns=(),
        ports=EMPTY_OP_PORT_CONTRACT, quant=EMPTY_OP_QUANT_CONTRACT,
        sharding=EMPTY_OP_SHARDING_CONTRACT, execution=EMPTY_OP_EXECUTION_CONTRACT,
    )
    combine = replace(pack, op_id=prefix + ".combine", deps=(prefix + ".expert_down",))
    unpack = replace(pack, op_id=prefix + ".unpack", deps=(prefix + ".combine",))
    runtime = replace(case.runtime, moe_recipe="alltoall", kernels={})

    fm_ops = lower_fullmesh(
        (pack, dispatch, combine, unpack), selected={"dispatch_quant": "none"},
        runtime=runtime, prefix=prefix, tokens=4, top_k=layer.top_k, width=64,
        experts=layer.num_experts, ep=4, source_partitions=1,
        received_assignments=6.0, dtype="bf16", valid_tokens=2.0,
    )
    fm_by_id = {op.op_id: op for op in fm_ops}
    fm_dispatch = fm_by_id[prefix + ".dispatch"]
    assert not fm_dispatch.ports.input_shape.present
    assert fm_dispatch.ports.output_layout.value.shape.value == (6, 64)
    assert tuple(produced_values(fm_dispatch)[0]["logical_shape"]) == (6, 64)
    fm_combine = fm_by_id[prefix + ".unpack"]
    assert not fm_combine.ports.input_shape.present
    assert fm_combine.semantic_shape == (2, 64)
    assert fm_combine.local_shape == (2, 64)
    assert fm_combine.padded_shape == (4, 64)
    assert fm_combine.launch_shape == (4, 64)
    assert fm_combine.ports.output_layout.value.shape.value == (2, 64)
    assert fm_combine.ports.output_layout.value.storage_shape.value == (4, 64)

    gate = gemm_op(
        op_id=prefix + ".expert_up", deps=(dispatch.op_id,), stage=0, layer=layer.index,
        requests=(), m=6, n=128, k=64, quant=case.model.quant.value,
        category="routed_expert", phase="decode",
    )
    down = gemm_op(
        op_id=prefix + ".expert_down", deps=(gate.op_id,), stage=0, layer=layer.index,
        requests=(), m=6, n=64, k=128, quant=case.model.quant.value,
        category="routed_expert", phase="decode",
    )
    v2_ops = lower_v2(
        (pack, dispatch, gate, down, combine, unpack), selected={"global_bs": 16},
        runtime=runtime, prefix=prefix, tokens=4, top_k=layer.top_k, width=64,
        experts=layer.num_experts, ep=4, source_partitions=1,
        received_assignments=6.0, dtype="bf16",
    )
    v2_by_id = {op.op_id: op for op in v2_ops}
    cap = 16 * min(layer.num_experts // 4, layer.top_k)
    v2_dispatch = v2_by_id[prefix + ".dispatch"]
    assert not v2_dispatch.ports.input_shape.present
    assert v2_dispatch.local_shape == (4, 64)
    assert v2_dispatch.ports.output_layout.value.shape.value == (6, 64)
    v2_gate = v2_by_id[prefix + ".expert_up"]
    assert v2_gate.execution.matrix.value.matrix_input_capacity_shape.value == (cap, 64)
    assert v2_gate.execution.matrix.value.matrix_output_capacity_shape.value == (cap, 128)
    assert v2_gate.ports.output_layout.value.shape.value == (cap, 128)
    v2_combine = v2_by_id[prefix + ".unpack"]
    assert not v2_combine.ports.input_shape.present
    assert v2_combine.local_shape == (4, 64)


def test_local_expert_reduce_tag_activation_preserves_2d_shapes_and_typed_essence_dp_rejection() -> None:
    assert "physical_shape" not in inspect.signature(comm_op).parameters

    caller = AllGatherExpertCaller(tokens=8, top_k=2, experts=16, ep=4)
    act = vector_op(
        op_id="s0.l1.expert_act", deps=("s0.l1.expert_up",), stage=0, layer=1, requests=("req",),
        elements=16 * 64, ops_per_element=4, dtype="bf16", family="swiglu",
        phase="decode", recipe="grouped_swiglu", shape=Slot.of((16, 64)),
        quant_contract=OpQuantContract(
            activation_scale_shape=Slot.of((16,)), activation_scale_bytes=Slot.of(64.0),
        ),
    )
    tagged = caller.tag_activation(act, 4.0)
    assert tagged.local_shape == (4, 64)
    assert tagged.semantic_shape == (4, 64)
    assert tagged.padded_shape == (4, 64)
    assert tagged.launch_shape == (4, 64)
    assert tagged.ports.output_shape.value == (4, 64)
    assert tagged.quant.activation_scale_shape.value == (4,)
    assert tagged.quant.activation_scale_bytes.value == 16.0
    assert tagged.vector_ops == act.vector_ops / 4.0

    case = compose_case("glm-5.3-flash", _A3, options={"layers": 4, "tp": 4, "ep": 4, "admission_mode": _PROBE})
    layer = next(plan for plan in case.model.layer_plans if plan.num_experts)
    typed_runtime = Software(
        moe_recipe=LOCAL_EXPERT_REDUCE,
        metadata=(),
        engine_feature_essence=Slot.of(
            EngineFeatureEssenceIR(expert_placement=ExpertPlacementPolicy(shared_expert_dp=True)),
        ),
    )
    with pytest.raises(ModelingError, match="local_expert_reduce_rejects_shared_expert_data_parallel_layout"):
        select_local_expert_reduce(typed_runtime, layer, ParallelSpec(tp=4, ep=4), case.model, tokens=4)


def test_attn_res_point_preserves_2d_shapes_without_vector_work_note() -> None:
    case = compose_case("kimi-k3.1", _A5, options={"layers": 4, "tp": 4, "ep": 4, "admission_mode": _PROBE})
    tokens_local = 4
    hidden = case.model.hidden_size
    result = attn_res_point(
        {
            "prefix": "s0.l0.attn_res",
            "stage": 0,
            "layer": 0,
            "requests": ("req",),
            "model": case.model,
            "mode": "prefill",
            "tokens": tokens_local,
            "structure_block": "attention",
            "attnres_shipping_arch": "arch35",
        },
        prefix_id="s0.l0.embed",
        addend_id=None,
        bank_ids=(None, None),
        valid_blocks=0,
        write_slot=0,
        output_norm=True,
        mix=True,
        materialize=False,
        tokens_local=tokens_local,
        bank_capacity=2,
        block_token_stride=2 * hidden,
    )
    (op,) = result.ops
    expected_shape = (tokens_local, hidden)
    assert op.semantic_shape == expected_shape
    assert op.local_shape == expected_shape
    assert op.padded_shape == expected_shape
    assert op.launch_shape == expected_shape
    assert op.source_boundary == "kernel"
    assert op.layout == "contiguous"
    assert op.coverage == "complete_source_call"
    assert not any(note.startswith("vector_work=") for note in op.notes)


def test_unfused_geglu_emits_ssa_gelu_and_product_with_both_affine_views() -> None:
    packed = _producer("s0.l0.gate_up", (3, 16), "bf16")
    gelu, product = unfused_geglu(
        op_id="s0.l0.swiglu", deps=(packed.op_id,), rows=3, width=8, stage=0, layer=0,
        requests=("req",), dtype="bf16", phase="decode",
    )
    assert gelu.family == "gelu"
    assert gelu.recipe == "geglu_gelu"
    assert gelu.execution.pointwise.activation.value == "gelu_tanh"
    assert isinstance(gelu.semantics.value, VectorSemantics)
    assert gelu.vector_ops == 7 * 3 * 8
    assert gelu.ports.affine_realizations[0].shared_temporary == "s0.l0.swiglu.gate"

    assert product.family == "elementwise"
    assert product.recipe == "geglu_product"
    assert isinstance(product.semantics.value, VectorSemantics)
    assert product.vector_ops == 3 * 8
    assert product.ports.affine_realizations[0].shared_temporary == "s0.l0.swiglu.up"

    prepared = _rank_inputs(RankOps(0, (packed, gelu, product)))
    assert [
        (transfer.kind, transfer.source.offset_bits, transfer.destination.payload_bytes)
        for transfer in prepared.affine.transfers.values()
    ] == [("Slice", 0, 48), ("Slice", 128, 48)]
    assert len(prepared.affine.verdicts) == 2
    assert all(isinstance(v, MaterializeGlueOpWitness) for v in prepared.affine.verdicts.values())

    single_packed = _producer("s0.l0.gate_up_1row", (1, 16), "bf16")
    single_gelu, single_product = unfused_geglu(
        op_id="s0.l0.swiglu_1row", deps=(single_packed.op_id,), rows=1, width=8, stage=0, layer=0,
        requests=("req",), dtype="bf16", phase="decode",
    )
    single_prepared = _rank_inputs(RankOps(0, (single_packed, single_gelu, single_product)))
    assert not single_prepared.affine.transfers
    assert len(single_prepared.affine.verdicts) == 2
    assert all(isinstance(v, AliasZeroCopyWitness) for v in single_prepared.affine.verdicts.values())

    gate_sep = _producer("s0.l0.gate", (3, 8), "bf16")
    up_sep = _producer("s0.l0.up", (3, 8), "bf16")
    split_gelu, split_product = unfused_geglu(
        op_id="s0.l0.swiglu_split", deps=(gate_sep.op_id, up_sep.op_id), rows=3, width=8,
        stage=0, layer=0, requests=("req",), dtype="bf16", phase="decode", split_projection=True,
    )
    assert not split_gelu.ports.affine_realizations
    assert not split_product.ports.affine_realizations
    assert split_gelu.deps == (gate_sep.op_id,)
    assert split_product.deps == (split_gelu.op_id, up_sep.op_id)

    gemma_case = compose_case("gemma-4-31b", _A5, options={
        "admission_mode": _PROBE, "language_model_only": True,
        "tp": 4, "ep": 1, "quant": "bf16", "layers": 1, "sp": False,
    })
    gemma_eval = evaluate_step(
        gemma_case, StepRequest("prefill", 4, 128, 1, scope="model", admission_mode=_PROBE),
    )
    assert gemma_eval.span_ms > 0.0


def test_restore_expert_tp_output_builds_ssa_allreduce_from_unpack() -> None:
    expert_down = _producer("s0.l1.expert_down", (8, 64), "bf16")
    reduce_op = comm_op(
        op_id="s0.l1.expert_reduce", deps=(expert_down.op_id,), stage=0, layer=1, requests=("req",),
        family="allreduce", phase="decode", recipe="tp_allreduce", link_bytes=1536.0, shape=(8, 64),
        dtype="bf16",
        sharding=OpShardingContract(
            comm_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(4),
        ),
    )
    unpack_op = vector_op(
        op_id="s0.l1.unpack", deps=(reduce_op.op_id,), stage=0, layer=1, requests=("req",),
        elements=4 * 64, ops_per_element=0, dtype="bf16", family="routing", phase="decode",
        recipe="moe_route_unpack", shape=Slot.of((4, 64)),
        ports=OpPortContract(payload_producer=Slot.of(NodeId(reduce_op.op_id))),
    )
    restored, last_id = restore_expert_tp_output(
        (expert_down, reduce_op, unpack_op), prefix="s0.l1", tokens=4, top_k=2, last=unpack_op.op_id,
    )
    assert last_id == "s0.l1.expert_reduce"
    by_id = {op.op_id: op for op in restored}
    new_unpack = by_id["s0.l1.unpack"]
    new_reduce = by_id["s0.l1.expert_reduce"]
    assert new_unpack.deps == (expert_down.op_id,)
    assert new_unpack.ports.input_shape.value == (8, 64)
    assert new_unpack.ports.output_shape.value == (4, 64)
    assert new_reduce.deps == (new_unpack.op_id,)
    assert new_reduce.local_shape == (4, 64)
    assert new_reduce.ports.input_shape.value == (4, 64)
    assert new_reduce.ports.output_shape.value == (4, 64)
    assert new_reduce.link_bytes == pytest.approx(2 * 3 / 4 * 4 * 64 * 2)


def test_bind_allgather_expert_inputs_preserves_pack_scale_outputs() -> None:
    scale_gather = vector_op(
        op_id="s0.l1.moe_scale_gather", deps=(), stage=0, layer=1, requests=(),
        elements=16, ops_per_element=0, dtype="fp32", family="allgather", phase="decode",
        recipe="moe_ep_allgather", shape=Slot.of((16,)),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("ep"))),
    )
    pack = vector_op(
        op_id="s0.l1.pack", deps=(), stage=0, layer=1, requests=(),
        elements=16 * 64, ops_per_element=0, dtype="int8", family="routing", phase="decode",
        recipe="moe_route_pack", shape=Slot.of((16, 64)),
        ports=OpPortContract(payload_producer=Slot.of(NodeId("s0.l1.moe_hidden_gather"))),
        execution=OpExecutionContract(token_work=OpTokenWorkContract(payload_rows=Slot.of(16))),
    )
    gate = vector_op(
        op_id="s0.l1.expert_up", deps=("s0.l1.pack",), stage=0, layer=1, requests=(),
        elements=16 * 64, ops_per_element=0, dtype="bf16", family="grouped_gemm", phase="decode",
        recipe="grouped_gemm", shape=Slot.of((16, 128, 64)),
        quant_contract=OpQuantContract(
            activation_format=Slot.of(DTypeCode.INT8),
            activation_scale_shape=Slot.of((16,)),
            activation_scale_format=Slot.of("fp32"),
            activation_scale_bytes=Slot.of(64.0),
            activation_group_size=Slot.of(64),
        ),
    )
    bound = bind_allgather_expert_inputs((scale_gather, pack, gate), prefix="s0.l1")
    bound_pack = next(op for op in bound if op.op_id == "s0.l1.pack")
    assert not bound_pack.ports.input_shape.present
    assert bound_pack.ports.output_layout.value.shape.value == (16, 64)
    assert tuple(produced_values(bound_pack)[0]["logical_shape"]) == (16, 64)
    assert "activation_scales" in bound_pack.returns
    assert {v["output"] for v in produced_values(bound_pack)} >= {"output", "activation_scales"}
