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
from collections.abc import Mapping
from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.ops import _comm_logical, _gemm_logical, _vector_logical
from mindie_agent.sim.hub.graph_rewrite import (
    AffineLogicalRankRewrite,
    executable_edges_logical,
    prepare_affine_ports_logical,
)
from mindie_agent.sim.ir.affine_legalize import AliasZeroCopyWitness, MaterializeGlueOpWitness
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR, ExpertPlacementPolicy
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import LogicalMatrixGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpExecutionContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics, VectorSemantics
from mindie_agent.sim.ir.provenance import export_provenance_records
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.attnres_builders import (
    AttnResFrontendState,
    attn_res_point_logical,
)
from mindie_agent.sim.prediction.frontend.gated_activation import unfused_geglu_logical
from mindie_agent.sim.prediction.frontend.local_expert_reduce import (
    LOCAL_EXPERT_REDUCE,
    AllGatherExpertCaller,
)
from mindie_agent.sim.prediction.frontend.local_expert_reduce import (
    select as select_local_expert_reduce,
)
from mindie_agent.sim.prediction.frontend.matrix_replay import matrix_kernel_spec_logical
from mindie_agent.sim.prediction.frontend.mc2_fullmesh_calls import lower_fullmesh_logical
from mindie_agent.sim.prediction.frontend.mc2_v2_calls import lower_v2_logical
from mindie_agent.sim.prediction.frontend.moe_caller_plan import (
    AllGatherTokenPartition,
    bind_allgather_expert_inputs_logical,
    restore_expert_tp_output_logical,
)
from mindie_agent.sim.prediction.frontend.moe_payloads import plain_dispatch_logical
from mindie_agent.sim.prediction.frontend.moe_transport_builders import (
    _MoeTokenPartition,
    split_ep_alltoall_down_overlap_logical,
    split_ep_alltoall_up_overlap_logical,
)
from mindie_agent.sim.prediction.frontend.moe_transport_config import AllGatherQuantization
from mindie_agent.sim.prediction.values.typed import LoweringValue, produced_values_logical
from mindie_agent.sim.prediction.values.uses import producer_input_values_logical
from mindie_agent.sim.public.sdk import compose_case, evaluate_step
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"

pytestmark = pytest.mark.tier0


def _producer(op_id: str, shape: tuple[int, ...], dtype: str = "bf16") -> LogicalOpNode:
    return _vector_logical(
        op_id=op_id, deps=(), stage=0, layer=0, requests=("req",),
        shape=shape, dtype=dtype, family="elementwise", phase="decode", semantic_family="producer",
    )


def _prepare_affine_logical(
    nodes: tuple[LogicalOpNode, ...],
) -> tuple[AffineLogicalRankRewrite, dict[str, tuple[tuple[str, ...], tuple[str, ...]]]]:
    by_id = {node.op_id: node for node in nodes}
    values = {node.op_id: produced_values_logical(node) for node in nodes}
    edges = {
        node.op_id: (tuple(d for d in node.data_deps if d not in node.control_deps), node.control_deps)
        for node in nodes
    }

    def _bind(
        node: LogicalOpNode,
        deps: tuple[str, ...],
        vals: Mapping[str, tuple[LoweringValue, ...]],
        _by_id: Mapping[str, LogicalOpNode],
    ) -> tuple[LoweringValue, ...]:
        return producer_input_values_logical(replace(node, data_deps=deps), vals)

    affine = prepare_affine_ports_logical(nodes, 0, by_id, values, edges, _bind, frozenset(), {})
    executable = executable_edges_logical(affine.nodes, edges, frozenset(), {})
    return affine, executable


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
    nodes = part.prepare_logical(
        prefix="s0.l0", input_id="s0.l0.norm", logits_id="s0.l0.router",
        width=4096, experts=64, stage=0, layer=0, requests=("req",),
        phase="decode", dtype="bf16", logits_dtype="fp32",
    )
    by_id = {node.op_id: node for node in nodes}
    quant_op = by_id["s0.l0.moe_input_quant"]
    scale_gather = by_id["s0.l0.moe_scale_gather"]
    hidden_gather = by_id["s0.l0.moe_hidden_gather"]
    logits_gather = by_id["s0.l0.moe_logits_gather"]
    assert quant_op.execution.lowering.native_kind.value.value == expected_native
    assert len(quant_op.ports.tensor_inputs) == 1
    assert quant_op.ports.tensor_inputs[0].producer.value == NodeId("s0.l0.moe_hidden_pad")
    assert scale_gather.ports.tensor_inputs[0].shape.value == expected_in
    assert scale_gather.ports.tensor_outputs[0].shape.value == expected_out
    assert scale_gather.logical_outputs[0].shape == expected_out
    assert scale_gather.ports.input_bindings.value[0].port == PortName("activation_scales")
    assert len(scale_gather.ports.tensor_inputs) == 1
    assert scale_gather.ports.tensor_inputs[0].producer.value == NodeId("s0.l0.moe_input_quant")
    assert len(scale_gather.ports.tensor_outputs) == 1
    assert scale_gather.ports.tensor_outputs[0].port == PortName("output")
    assert scale_gather.ports.tensor_outputs[0].shape.value == expected_out
    assert scale_gather.ports.tensor_outputs[0].dtype.value == DTypeCode(quant.scale_dtype)
    assert hidden_gather.ports.input_bindings.value[0].port == PortName("payload")
    assert hidden_gather.ports.tensor_inputs[0].shape.value == (16, 4096)
    assert hidden_gather.ports.tensor_outputs[0].shape.value == (64, 4096)
    assert len(hidden_gather.ports.tensor_inputs) == 1
    assert hidden_gather.ports.tensor_inputs[0].producer.value == NodeId("s0.l0.moe_input_quant")
    assert len(hidden_gather.ports.tensor_outputs) == 1
    assert hidden_gather.ports.tensor_outputs[0].shape.value == (64, 4096)
    assert hidden_gather.ports.tensor_outputs[0].dtype.value == DTypeCode(quant.payload_dtype)
    assert len(logits_gather.ports.tensor_inputs) == 1
    assert logits_gather.ports.tensor_inputs[0].producer.value == NodeId("s0.l0.moe_logits_pad")
    assert len(logits_gather.ports.tensor_outputs) == 1
    assert logits_gather.ports.tensor_outputs[0].shape.value == (64, 64)
    assert logits_gather.ports.tensor_outputs[0].dtype.value == DTypeCode.FP32

    fin_nodes = part.finalize_logical(
        prefix="s0.l0", source="s0.l0.expert_out", width=4096,
        stage=0, layer=0, requests=("req",), phase="decode", dtype="bf16",
    )
    scatter, trim = fin_nodes
    assert isinstance(scatter, LogicalOpNode)
    assert scatter.semantic_kind == "reduce_scatter"
    assert scatter.logical_outputs[0].shape == (16, 4096)
    assert scatter.logical_outputs[0].dtype == DTypeCode.BF16
    assert scatter.ports.tensor_inputs[0].shape.value == (64, 4096)
    assert scatter.ports.tensor_outputs[0].shape.value == (16, 4096)
    assert len(scatter.ports.tensor_inputs) == 1
    assert scatter.ports.tensor_inputs[0].producer.value == NodeId("s0.l0.expert_out")
    assert len(scatter.ports.tensor_outputs) == 1
    assert scatter.ports.tensor_outputs[0].shape.value == (16, 4096)
    assert scatter.ports.tensor_outputs[0].dtype.value == DTypeCode.BF16
    assert isinstance(trim, LogicalOpNode)
    assert trim.semantic_kind == "tensor_view"
    assert trim.logical_outputs[0].shape == (12, 4096)
    assert trim.logical_outputs[0].dtype == DTypeCode.BF16
    assert len(trim.ports.tensor_inputs) == 1
    assert trim.ports.tensor_inputs[0].producer.value == NodeId("s0.l0.moe_ep_reduce_scatter")
    assert len(trim.ports.tensor_outputs) == 1
    assert trim.ports.tensor_outputs[0].shape.value == (12, 4096)
    assert trim.ports.tensor_outputs[0].dtype.value == DTypeCode.BF16
    assert len(trim.ports.affine_realizations) == 1
    assert trim.ports.affine_realizations[0].intent == "auto"


def test_moe_token_partition_affine_dense_copy_and_zero_copy_trim() -> None:
    part = _MoeTokenPartition(
        full_rows=3, local_rows=2, tp=2, gather_output_materialization="per_rank_copy", padding="right_to_tp",
    )
    in_prod = _producer("s0.l0.norm", (3, 16))
    logits_prod = _producer("s0.l0.router", (3, 8), "fp32")
    prep = part.prepare_logical(
        prefix="s0.l0", input_id=in_prod.op_id, logits_id=logits_prod.op_id,
        width=16, experts=8, stage=0, layer=0, requests=("req",),
        phase="decode", dtype="bf16", logits_dtype="fp32",
    )
    by_id = {node.op_id: node for node in prep}
    assert all(isinstance(node, LogicalOpNode) for node in prep)
    assert by_id["s0.l0.mc2_input_pad"].ports.tensor_inputs[0].shape.value == (3, 16)
    assert by_id["s0.l0.mc2_input_pad"].logical_outputs[0].shape == (4, 16)
    assert by_id["s0.l0.mc2_input_pad"].logical_outputs[0].dtype == DTypeCode.BF16
    assert by_id["s0.l0.mc2_input_view"].logical_outputs[0].shape == (2, 16)
    assert by_id["s0.l0.mc2_input_view"].semantic_kind == "tensor_view"
    assert len(by_id["s0.l0.mc2_input_view"].ports.tensor_outputs) == 1
    assert by_id["s0.l0.mc2_input_view"].ports.tensor_outputs[0].shape.value == (2, 16)
    assert by_id["s0.l0.mc2_logits_view"].ports.tensor_outputs[0].shape.value == (2, 8)
    assert by_id["s0.l0.mc2_logits_view"].logical_outputs[0].dtype == DTypeCode.FP32
    assert len(by_id["s0.l0.mc2_input_view"].ports.affine_realizations) == 1

    shard = _producer("s0.l0.combine", (2, 16))
    fin = part.finalize_logical(
        prefix="s0.l0", source=shard.op_id, width=16, stage=0, layer=0,
        requests=("req",), phase="decode", dtype="bf16",
    )
    gather_node = fin[0]
    assert isinstance(gather_node, LogicalOpNode)
    assert gather_node.semantic_kind == "allgather"
    assert gather_node.logical_outputs[0].shape == (4, 16)
    assert len(gather_node.ports.tensor_outputs) == 1
    assert gather_node.ports.tensor_outputs[0].shape.value == (4, 16)
    copy_nodes = [node for node in fin if "gather_copy" in node.op_id]
    assert len(copy_nodes) == 2
    assert all(not node.execution.lowering.native_kind.present for node in copy_nodes)
    assert all(node.semantic_kind == "view" and node.ports.materialized == Slot.of(False) for node in copy_nodes)
    assert all(
        len(node.ports.tensor_outputs) == 1
        and node.ports.tensor_outputs[0].shape.value == (2, 16)
        and node.ports.tensor_outputs[0].layout.value.format == "ND"
        and produced_values_logical(node)[0]["materialized"] is False
        for node in copy_nodes
    )
    assert all(
        not node.execution.lowering.resource_work.present and not node.execution.memory.memory_accesses
        for node in copy_nodes
    )
    assert all(node.ports.affine_realizations[0].intent == "dense_copy" for node in copy_nodes)
    affine, executable = _prepare_affine_logical((shard, *fin))
    transfers = tuple(affine.transfers.values())
    assert tuple(t.kind for t in transfers) == ("TensorMove", "TensorMove")
    assert tuple(t.source.offset_bits for t in transfers) == (0, 512)
    assert all(isinstance(v, MaterializeGlueOpWitness) for v in affine.verdicts.values())
    assert all(transfer_id in executable for transfer_id in affine.transfers)
    assert fin[-1].op_id == "s0.l0.mc2_output_trim"
    assert fin[-1].logical_outputs[0].shape == (3, 16)
    assert len(fin[-1].ports.tensor_outputs) == 1
    assert fin[-1].ports.tensor_outputs[0].shape.value == (3, 16)

    view_part = _MoeTokenPartition(
        full_rows=3, local_rows=2, tp=2, gather_output_materialization="view", padding="right_to_tp",
    )
    view_fin = view_part.finalize_logical(
        prefix="s0.l0", source=shard.op_id, width=16, stage=0, layer=0,
        requests=("req",), phase="decode", dtype="bf16",
    )
    assert len(view_fin[-1].ports.affine_realizations) == 1
    view_affine, _ = _prepare_affine_logical((shard, *view_fin))
    assert not view_affine.transfers


def test_ep_alltoall_up_and_down_overlap_derive_shapes_via_ssa() -> None:
    case = compose_case("glm-5.3-flash", _A5, options={"layers": 4, "tp": 2, "ep": 2, "admission_mode": _PROBE})
    quant = case.model.quant.value
    up = _gemm_logical(
        op_id="s0.l1.expert_up", deps=("s0.l1.dispatch",), stage=0, layer=1, requests=("req",),
        m=8, n=128, k=64, quant=quant, category="routed_expert", phase="decode",
    )
    up_parts, last_up = split_ep_alltoall_up_overlap_logical(
        up, {"ep_alltoall": True, "overlap": 0.25}, dispatch_overlap_id="s0.l1.dispatch_overlap",
        row_cut=(6, 2),
    )
    mat_up = [node for node in up_parts if node.semantic_kind != "tensor_view"]
    assert [node.logical_attrs.matrix_geometry.value for node in mat_up] == [
        LogicalMatrixGeometry(6, 128, 64),
        LogicalMatrixGeometry(2, 128, 64),
    ]
    assert [node.logical_outputs[0].shape for node in mat_up] == [(6, 128), (2, 128)]
    assert [
        (spec.m, spec.n, spec.k)
        for spec in (
            matrix_kernel_spec_logical(
                node,
                node.execution.matrix.value_or(MatrixExecutionDeclaration()),
                dims=(
                    node.logical_attrs.matrix_geometry.value.m,
                    node.logical_attrs.matrix_geometry.value.n,
                    node.logical_attrs.matrix_geometry.value.k,
                ),
            )
            for node in mat_up
        )
    ] == [(6, 128, 64), (2, 128, 64)]
    assert last_up == "s0.l1.expert_up_overlap"

    down = _gemm_logical(
        op_id="s0.l1.expert_down", deps=("s0.l1.expert_act",), stage=0, layer=1, requests=("req",),
        m=8, n=64, k=128, quant=quant, category="routed_expert", phase="decode",
    )
    down_parts, first_id, second_id = split_ep_alltoall_down_overlap_logical(
        down, {"ep_alltoall": True, "overlap": 0.25, "ep": 4},
    )
    assert (first_id, second_id) == ("s0.l1.expert_down", "s0.l1.expert_down_overlap")
    assert (
        down_parts[0].logical_attrs.matrix_geometry.value.n
        + down_parts[1].logical_attrs.matrix_geometry.value.n
        == 64
    )
    assert all(
        node.logical_outputs[0].shape == (
            node.logical_attrs.matrix_geometry.value.m,
            node.logical_attrs.matrix_geometry.value.n,
        )
        for node in down_parts
    )
    assert [
        matrix_kernel_spec_logical(node, node.execution.matrix.value_or(MatrixExecutionDeclaration())).m
        for node in down_parts
    ] == [8, 8]


def test_mc2_fullmesh_and_v2_preserve_dispatch_combine_and_capacity_ports() -> None:
    case = compose_case(
        "glm-5.3-flash", _A5,
        options={"layers": 4, "tp": 4, "ep": 4, "quant": "bf16", "admission_mode": _PROBE},
    )
    layer = next(plan for plan in case.model.layer_plans if plan.num_experts)
    prefix = f"s0.l{layer.index}"
    dispatch_nodes, *_ = plain_dispatch_logical(
        prefix=prefix, plan=layer, stage=0, requests=(), deps=(prefix + ".pack",),
        mode="decode", tokens=4, latent=64, ep=4,
        collective_meta=(), dispatch_row_bytes=128, dispatch_exchange_bytes=384,
        dispatch_quant_meta=(), mask_meta=(), source_traffic=None,
        exchange_options={"ep_alltoall": False, "overlap": 0.0, "eplb": 1.0, "ranks_per_node": 4},
        exchange_factor=1.0, receive_rows=6, gate_row_cut=None, received_dtype="bf16",
        received_row_bytes=128, needs_reorder=False, phys_local_experts=layer.num_experts // 4,
    )
    (dispatch,) = dispatch_nodes
    pack = replace(
        dispatch, op_id=prefix + ".pack", data_deps=(),
        logical_outputs=(TensorSpec("output", (4, 64), DTypeCode.BF16, 4 * 64 * 2),),
        ports=EMPTY_OP_PORT_CONTRACT, quant=EMPTY_OP_QUANT_CONTRACT,
        sharding=EMPTY_OP_SHARDING_CONTRACT, execution=EMPTY_OP_EXECUTION_CONTRACT,
    )
    combine = replace(pack, op_id=prefix + ".combine", data_deps=(prefix + ".expert_down",))
    unpack = replace(pack, op_id=prefix + ".unpack", data_deps=(prefix + ".combine",))
    runtime = replace(case.runtime, moe_recipe="alltoall", kernels={})

    fm_nodes = lower_fullmesh_logical(
        (pack, dispatch, combine, unpack), selected={"dispatch_quant": "none"},
        runtime=runtime, prefix=prefix, tokens=4, top_k=layer.top_k, width=64,
        experts=layer.num_experts, ep=4, source_partitions=1,
        received_assignments=6.0, dtype="bf16", valid_tokens=2.0,
    )
    fm_by_id = {node.op_id: node for node in fm_nodes}
    fm_dispatch = fm_by_id[prefix + ".dispatch"]
    assert not fm_dispatch.ports.input_shape.present
    assert fm_dispatch.ports.output_layout.value.shape.value == (6, 64)
    assert tuple(produced_values_logical(fm_dispatch)[0]["logical_shape"]) == (6, 64)
    fm_combine = fm_by_id[prefix + ".unpack"]
    assert not fm_combine.ports.input_shape.present
    assert fm_combine.logical_outputs[0].shape == (2, 64)
    assert fm_combine.ports.output_layout.value.shape.value == (2, 64)
    assert fm_combine.ports.output_layout.value.storage_shape.value == (4, 64)

    gate = _gemm_logical(
        op_id=prefix + ".expert_up", deps=(dispatch.op_id,), stage=0, layer=layer.index,
        requests=(), m=6, n=128, k=64, quant=case.model.quant.value,
        category="routed_expert", phase="decode",
    )
    down = _gemm_logical(
        op_id=prefix + ".expert_down", deps=(gate.op_id,), stage=0, layer=layer.index,
        requests=(), m=6, n=64, k=128, quant=case.model.quant.value,
        category="routed_expert", phase="decode",
    )
    v2_nodes = lower_v2_logical(
        (pack, dispatch, gate, down, combine, unpack), selected={"global_bs": 16},
        runtime=runtime, prefix=prefix, tokens=4, top_k=layer.top_k, width=64,
        experts=layer.num_experts, ep=4, source_partitions=1,
        received_assignments=6.0, dtype="bf16",
    )
    v2_by_id = {node.op_id: node for node in v2_nodes}
    cap = 16 * min(layer.num_experts // 4, layer.top_k)
    v2_dispatch = v2_by_id[prefix + ".dispatch"]
    assert not v2_dispatch.ports.input_shape.present
    assert v2_dispatch.logical_outputs[0].shape == (4, 64)
    assert v2_dispatch.ports.output_layout.value.shape.value == (6, 64)
    v2_gate = v2_by_id[prefix + ".expert_up"]
    assert v2_gate.execution.matrix.value.matrix_input_capacity_shape.value == (cap, 64)
    assert v2_gate.execution.matrix.value.matrix_output_capacity_shape.value == (cap, 128)
    assert v2_gate.ports.output_layout.value.shape.value == (cap, 128)
    v2_combine = v2_by_id[prefix + ".unpack"]
    assert not v2_combine.ports.input_shape.present
    assert v2_combine.logical_outputs[0].shape == (4, 64)


def test_local_expert_reduce_tag_activation_preserves_2d_shapes_and_typed_essence_dp_rejection() -> None:
    assert "physical_shape" not in inspect.signature(_comm_logical).parameters
    assert "physical_shape" not in LogicalOpNode.__dataclass_fields__

    caller = AllGatherExpertCaller(tokens=8, top_k=2, experts=16, ep=4)
    act = _vector_logical(
        op_id="s0.l1.expert_act", deps=("s0.l1.expert_up",), stage=0, layer=1, requests=("req",),
        shape=(16, 64), dtype="bf16", family="swiglu", phase="decode", semantic_family="grouped_swiglu",
        quant_contract=OpQuantContract(
            activation_scale_shape=Slot.of((16,)), activation_scale_bytes=Slot.of(64.0),
        ),
    )
    tagged = caller.tag_activation_logical(act, 4.0)
    assert tagged.logical_outputs[0].shape == (4, 64)
    assert tagged.logical_outputs[0].logical_bytes == 4 * 64 * 2
    assert tagged.quant.activation_scale_shape.value == (4,)
    assert tagged.quant.activation_scale_bytes.value == 16.0

    case = compose_case("glm-5.3-flash", _A3, options={"layers": 4, "tp": 4, "ep": 4, "admission_mode": _PROBE})
    layer = next(plan for plan in case.model.layer_plans if plan.num_experts)
    typed_runtime = Software(
        moe_recipe=LOCAL_EXPERT_REDUCE,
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
    result = attn_res_point_logical(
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
    (node,) = result.nodes
    expected_shape = (tokens_local, hidden)
    assert node.logical_outputs[0].shape == expected_shape
    assert node.logical_outputs[0].dtype == DTypeCode.BF16
    assert node.execution.lowering.native_kind.value.value == "AttnResFwd"
    assert node.ports.tensor_outputs[0].port == PortName("hidden_states")
    assert node.ports.tensor_outputs[0].shape == Slot.of(expected_shape)
    assert not any(rec.label == "vector_work" for rec in export_provenance_records(node.provenance))


def test_attn_res_prefix_consumes_the_unmixed_result_across_layers() -> None:
    case = compose_case("kimi-k3", _A5, options={"layers": 4, "tp": 4, "ep": 4, "admission_mode": _PROBE})
    state = AttnResFrontendState.start(
        model=case.model, runtime=case.runtime, ready="embedding", tokens=2, mode="decode",
        requests=("r",), machine=case.machine,
    )
    layer0, layer1 = case.model.layer_plans[:2]
    state.prepare_logical(prefix="l0.a", layer=layer0, stage=0)
    state.attention_added_logical(prefix="l0.f", layer=layer0, stage=0, attention_id="attention0")
    state.defer_mlp("mlp0")
    (producer,) = state.prepare_logical(prefix="l1.a", layer=layer1, stage=0).nodes
    (consumer,) = state.attention_added_logical(
        prefix="l1.f", layer=layer1, stage=0, attention_id="attention1",
    ).nodes
    assert producer.input_producers[0] == (0, "attention0", "output")
    assert consumer.input_producers[0] == (0, producer.op_id, "prefix_out")
    assert consumer.logical_inputs[0] == next(t for t in producer.logical_outputs if t.name == "prefix_out")
    assert consumer.ports.tensor_inputs[0].producer_port.value == PortName("prefix_out")
    assert producer.ports.primary_output.value == PortName("hidden_states")


def test_unfused_geglu_emits_ssa_gelu_and_product_with_both_affine_views() -> None:
    packed = _producer("s0.l0.gate_up", (3, 16), "bf16")
    gelu, product = unfused_geglu_logical(
        op_id="s0.l0.swiglu", deps=(packed.op_id,), rows=3, width=8, stage=0, layer=0,
        requests=("req",), dtype="bf16", phase="decode",
    )
    assert gelu.semantic_kind == "gelu"
    assert gelu.execution.pointwise.activation.value == "gelu_tanh"
    assert isinstance(gelu.semantics.value, VectorSemantics)
    assert len(gelu.semantics.value.terms) == 7
    assert gelu.logical_outputs[0].shape == (3, 8)
    assert gelu.ports.affine_realizations[0].shared_temporary == "s0.l0.swiglu.gate"

    assert product.semantic_kind == "elementwise"
    assert isinstance(product.semantics.value, VectorSemantics)
    assert len(product.semantics.value.terms) == 1
    assert product.logical_outputs[0].shape == (3, 8)
    assert product.ports.affine_realizations[0].shared_temporary == "s0.l0.swiglu.up"

    affine, _ = _prepare_affine_logical((packed, gelu, product))
    assert [
        (transfer.kind, transfer.source.offset_bits, transfer.destination.payload_bytes)
        for transfer in affine.transfers.values()
    ] == [("Slice", 0, 48), ("Slice", 128, 48)]
    assert len(affine.verdicts) == 2
    assert all(isinstance(v, MaterializeGlueOpWitness) for v in affine.verdicts.values())

    single_packed = _producer("s0.l0.gate_up_1row", (1, 16), "bf16")
    single_gelu, single_product = unfused_geglu_logical(
        op_id="s0.l0.swiglu_1row", deps=(single_packed.op_id,), rows=1, width=8, stage=0, layer=0,
        requests=("req",), dtype="bf16", phase="decode",
    )
    single_affine, _ = _prepare_affine_logical((single_packed, single_gelu, single_product))
    assert not single_affine.transfers
    assert len(single_affine.verdicts) == 2
    assert all(isinstance(v, AliasZeroCopyWitness) for v in single_affine.verdicts.values())

    gate_sep = _producer("s0.l0.gate", (3, 8), "bf16")
    up_sep = _producer("s0.l0.up", (3, 8), "bf16")
    split_gelu, split_product = unfused_geglu_logical(
        op_id="s0.l0.swiglu_split", deps=(gate_sep.op_id, up_sep.op_id), rows=3, width=8,
        stage=0, layer=0, requests=("req",), dtype="bf16", phase="decode", split_projection=True,
    )
    assert not split_gelu.ports.affine_realizations
    assert not split_product.ports.affine_realizations
    assert split_gelu.data_deps == (gate_sep.op_id,)
    assert split_product.data_deps == (split_gelu.op_id, up_sep.op_id)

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
    reduce_node = _comm_logical(
        op_id="s0.l1.expert_reduce", deps=(expert_down.op_id,), stage=0, layer=1, requests=("req",),
        family="allreduce", phase="decode", shape=(8, 64), dtype="bf16",
        sharding=OpShardingContract(
            comm_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(4),
        ),
    )
    unpack_node = _vector_logical(
        op_id="s0.l1.unpack", deps=(reduce_node.op_id,), stage=0, layer=1, requests=("req",),
        shape=(4, 64), dtype="bf16", family="routing", phase="decode",
        semantic_family="moe_route_unpack",
        ports=OpPortContract(payload_producer=Slot.of(NodeId(reduce_node.op_id))),
    )
    restored, last_id = restore_expert_tp_output_logical(
        (expert_down, reduce_node, unpack_node), prefix="s0.l1", tokens=4, top_k=2, last=unpack_node.op_id,
    )
    assert last_id == "s0.l1.expert_reduce"
    by_id = {node.op_id: node for node in restored}
    new_unpack = by_id["s0.l1.unpack"]
    new_reduce = by_id["s0.l1.expert_reduce"]
    assert new_unpack.data_deps == (expert_down.op_id,)
    assert len(new_unpack.ports.tensor_inputs) == 1
    assert new_unpack.ports.tensor_inputs[0].producer.value == NodeId(expert_down.op_id)
    assert new_unpack.ports.tensor_inputs[0].shape.value == (8, 64)
    assert len(new_unpack.ports.tensor_outputs) == 1
    assert new_unpack.ports.tensor_outputs[0].shape.value == (4, 64)
    assert new_reduce.data_deps == (new_unpack.op_id,)
    assert new_reduce.logical_outputs[0].shape == (4, 64)
    assert new_reduce.logical_outputs[0].logical_bytes == 4 * 64 * 2
    assert new_reduce.semantics.present and isinstance(new_reduce.semantics.value, CollectiveSemantics)
    assert new_reduce.semantics.value.collective_kind == "allreduce"
    assert new_reduce.semantics.value.comm_domain == "tp"


def test_bind_allgather_expert_inputs_preserves_pack_scale_outputs() -> None:
    scale_gather = _vector_logical(
        op_id="s0.l1.moe_scale_gather", deps=(), stage=0, layer=1, requests=(),
        shape=(16,), dtype="fp32", family="allgather", phase="decode",
        semantic_family="moe_ep_allgather",
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("ep"))),
    )
    hidden = replace(scale_gather, op_id="s0.l1.moe_hidden_gather", logical_outputs=(
        TensorSpec("output", (16, 64), DTypeCode.INT8, 1024),
    ))
    ids = _producer("s0.l1.ids", (16, 2), "int32")
    pack = _vector_logical(
        op_id="s0.l1.pack", deps=(hidden.op_id, ids.op_id), stage=0, layer=1, requests=(),
        shape=(16, 64), dtype="int8", family="routing", phase="decode",
        semantic_family="moe_route_pack",
        ports=OpPortContract(payload_producer=Slot.of(NodeId("s0.l1.moe_hidden_gather"))),
        execution=OpExecutionContract(token_work=OpTokenWorkContract(payload_rows=Slot.of(16))),
    )
    gate = _vector_logical(
        op_id="s0.l1.expert_up", deps=("s0.l1.pack",), stage=0, layer=1, requests=(),
        shape=(16, 128, 64), dtype="bf16", family="grouped_gemm", phase="decode",
        semantic_family="grouped_gemm",
        quant_contract=OpQuantContract(
            activation_format=Slot.of(DTypeCode.INT8),
            activation_scale_shape=Slot.of((16,)),
            activation_scale_format=Slot.of(DTypeCode.FP32),
            activation_scale_bytes=Slot.of(64.0),
            activation_group_size=Slot.of(64),
        ),
    )
    pack = replace(
        pack, logical_inputs=(hidden.logical_outputs[0], ids.logical_outputs[0]),
        input_producers=((0, hidden.op_id, "output"), (1, ids.op_id, "output")),
    )
    bound = bind_allgather_expert_inputs_logical(
        (hidden, ids, scale_gather, pack, gate), prefix="s0.l1",
        caller=AllGatherExpertCaller(16, 2, 8, 2), ep_owner=1,
    )
    bound_pack = next(node for node in bound if node.op_id == "s0.l1.pack")
    assert not bound_pack.ports.input_shape.present
    assert bound_pack.ports.output_layout.value.shape.value == (16, 64)
    assert tuple(produced_values_logical(bound_pack)[0]["logical_shape"]) == (16, 64)
    assert tuple(t.shape for t in bound_pack.logical_outputs) == ((16, 64), (32,), (4,), (16,))
    assert tuple(tuple(v["storage_shape"]) for v in produced_values_logical(bound_pack)) == ((32, 64), (32,), (4,), (32,))
    routing = bound_pack.execution.kernels.value.routing.value
    assert (routing.expert_range_start, routing.expert_range_end) == (4, 8)
    assert routing.has_input_scale and routing.quant_mode == "none"
    assert bound_pack.logical_outputs[-1].name == "activation_scales"
