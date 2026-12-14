# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock SSA and typed-port regressions for indexer/KeyPool frontend modules."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.conservation import (
    PublishedExitObligation,
    StepBoundary,
    derive_source_obligation_ledger,
)
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics, VectorSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.indexer_call_contracts import (
    MSA_ABI,
    MSA_RETURN_INDICES_VALUES,
    MSA_V2_ABI,
    SparseIndexerContract,
    make_op_logical,
)
from mindie_agent.sim.prediction.frontend.mla_head_builders import LogicalMlaBuilder
from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import index_arithmetic_dtype
from mindie_agent.sim.prediction.frontend.mla_indexer_selection import (
    build_semantic_index_selection_logical,
)
from mindie_agent.sim.prediction.frontend.native_index_pool_builders import (
    _logical_role,
    _producer_logical,
    _selection_logical,
    prepare_model,
)
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import RuntimeStackContext, Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerSequence, QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import StackValue
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_DECODE_CONTEXT = 4096
_KIMI_CONTEXT = 8192
_DECODE_BATCH = 8
_KIMI_BATCH = 4
_LAYERS_4 = 4
_TP_2 = 2
_DP_2 = 2
_EP_4 = 4
_EP_2 = 2
_DCP_2 = 2
_INDEX_HEADS = 8
_INDEX_DIM = 128
_MSA_QUERY_TOKENS = 4
_MSA_UNALIGNED_ROWS = 20
_MSA_ALIGNED_STRIDE = 32
_MSA_TOPK = 32
_MSA_SCANNED_ROWS = 256
_ROLLBACK_TAIL_CAPACITY = 8
_ROLLBACK_Q_LEN = 4
_ROLLBACK_CONTEXT = 64
_BF16_BYTES = 2
_FP32_BYTES = 4
_INT32_BYTES = 4
_SHARD_ROWS = 4
_ROW_SHARD_TP = 2


@dataclass(frozen=True, slots=True)
class _BindingOptions:
    options: Mapping[str, StackValue]


def test_native_keypool_ops_retire_legacy_output_shape_and_preserve_typed_ports() -> None:
    case = compose_case("glm-5.3-flash", _A5, options={
        "layers": _LAYERS_4, "tp": _TP_2, "ep": _EP_4, "dp": _DP_2,
        "quant": "w8a8_mxfp8", "kv_cache_dtype": "bf16",
        "sp": True, "enable_flashcomm1": True, "enable_npugraph_ex": True,
        "enable_shared_expert_dp": True, "enable_fused_mc2": 3,
        "stack_version": StackReleasePin.ASCEND_V0340RC1.value, "admission_mode": _PROBE,
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(
        StepRequest("decode", 1, _DECODE_CONTEXT, _DECODE_BATCH, scope="model", admission_mode=_PROBE),
    )
    nodes_by_suffix = {
        node.op_id.rsplit(".", 1)[-1]: node
        for node in invocation.logical_graph.nodes_by_rank[0][1]
        if node.op_id.startswith("s0.l3.")
    }

    gather = nodes_by_suffix["cann_keypool_state_gather"]
    assert not gather.ports.output_shape.present
    assert tuple(port.port.value for port in gather.ports.tensor_inputs) == ("self", "index")
    assert tuple(port.port.value for port in gather.ports.tensor_outputs) == ("out",)
    assert gather.semantics.present and isinstance(gather.semantics.value, VectorSemantics)
    gather_vals = produced_values_logical(gather)
    assert len(gather_vals) == 1 and gather_vals[0]["dtype"] == "fp32"

    key_pool = nodes_by_suffix["cann_key_pool"]
    assert not key_pool.ports.output_shape.present
    assert tuple(port.port.value for port in key_pool.ports.tensor_outputs) == ("output",)
    assert len(key_pool.logical_outputs[0].shape) == 2
    key_pool_vals = produced_values_logical(key_pool)
    assert len(key_pool_vals) == 1 and key_pool_vals[0]["dtype"] == "bf16"

    prep = nodes_by_suffix["cann_keypool_nonempty_inputs"]
    assert not prep.ports.output_shape.present
    assert tuple(port.port.value for port in prep.ports.tensor_outputs) == ("output", "nonempty_indices")
    assert prep.semantics.present and isinstance(prep.semantics.value, VectorSemantics)

    scorer = nodes_by_suffix["cann_pool_key_indexer"]
    assert not scorer.ports.output_shape.present
    assert tuple(port.port.value for port in scorer.ports.tensor_outputs) == ("output",)
    scorer_vals = produced_values_logical(scorer)
    assert len(scorer_vals) == 1 and scorer_vals[0]["dtype"] == "int32"

    packed = nodes_by_suffix["index_topk"]
    assert not packed.ports.output_shape.present
    assert tuple(port.port.value for port in packed.ports.tensor_outputs) == ("token_indices",)
    assert packed.semantics.present and isinstance(packed.semantics.value, VectorSemantics)

    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    conservation = plan.verify_work_conservation()
    assert conservation.present and conservation.value.is_clean


def test_native_keypool_rollback_cast_and_row_shard_allgather_use_ssa_builder() -> None:
    base_model = load_model("glm-5.3-flash")
    runtime = Software(max_model_len=_DECODE_CONTEXT, parallel=ParallelSpec(tp=_TP_2, ep=_EP_2))
    prepared_model = prepare_model(
        base_model, runtime, _BindingOptions({"tail_capacity": _ROLLBACK_TAIL_CAPACITY}),
    )
    plan = next(layer for layer in prepared_model.layer_plans if layer.index_kpool > 1)
    quant = prepared_model.quant.value
    views = (
        RequestView("r0", _ROLLBACK_Q_LEN, _ROLLBACK_CONTEXT, True, "decode"),
        RequestView("r1", _ROLLBACK_Q_LEN, _ROLLBACK_CONTEXT, True, "decode"),
    )
    padded_tokens = sum(view.q_len for view in views)
    builder = LogicalMlaBuilder("s0.l3", plan, 0, views, prepared_model, "decode")
    hidden_id = builder.vector(
        "norm1", (), padded_tokens * prepared_model.hidden_size, 0.0,
        shape=Slot.of((padded_tokens, prepared_model.hidden_size)),
    )
    query_id = builder.vector(
        "index_q", (hidden_id,), padded_tokens * plan.index_heads * plan.index_dim, 0.0,
        shape=Slot.of((padded_tokens, plan.index_heads, plan.index_dim)),
    )
    weights_id = builder.vector(
        "index_weights", (hidden_id,), padded_tokens * plan.index_heads, 0.0,
        shape=Slot.of((padded_tokens, plan.index_heads)),
    )

    prod_nodes, cache_id, *_ = _producer_logical(
        prefix=builder.prefix, common=builder.common, model=prepared_model, builder_quant=builder.quant,
        source=hidden_id, views=views, plan=plan, quant=quant, padded_tokens=padded_tokens,
    )
    cast_node = next(node for node in prod_nodes if node.op_id.endswith(".cann_keypool_rollback_gate_fp32"))
    rows = len(views) * _ROLLBACK_Q_LEN
    width = plan.index_dim
    assert cast_node.semantic_kind == "cast"
    assert cast_node.logical_inputs[0].dtype == DTypeCode.BF16
    assert cast_node.logical_outputs[0].dtype == DTypeCode.FP32
    assert cast_node.logical_outputs[0].shape == (rows, width)
    assert cast_node.logical_inputs[0].logical_bytes == rows * width * _BF16_BYTES
    assert cast_node.logical_outputs[0].logical_bytes == rows * width * _FP32_BYTES
    assert cast_node.semantics.present and isinstance(cast_node.semantics.value, VectorSemantics)
    assert len(cast_node.semantics.value.terms) == 1
    assert tuple(port.port.value for port in cast_node.ports.tensor_inputs) == ("x",)
    assert tuple(port.port.value for port in cast_node.ports.tensor_outputs) == ("output",)

    sel_nodes, *_ = _selection_logical(
        prefix=builder.prefix, common=builder.common, model=prepared_model, builder_quant=builder.quant,
        query=query_id, weights=weights_id, cache=cache_id, views=views,
        plan=plan, quant=quant, padded_tokens=padded_tokens,
        runtime=runtime, shard_sizes=(_SHARD_ROWS, _SHARD_ROWS),
        physical_rank=0, options={"return_value": True},
    )
    scorer = next(node for node in sel_nodes if node.op_id.endswith(".cann_pool_key_indexer"))
    assert not scorer.ports.output_shape.present
    assert tuple(port.port.value for port in scorer.ports.tensor_outputs) == ("output", "sparse_values")

    wire = next(node for node in sel_nodes if node.op_id.endswith(".index_kpool_row_shard_gather"))
    output_width = plan.index_topk + (plan.index_kpool - 1)
    assert wire.semantic_kind == "allgather"
    assert wire.logical_outputs[0].dtype == DTypeCode.INT32
    assert wire.logical_outputs[0].shape == (_ROW_SHARD_TP * _SHARD_ROWS, output_width)
    assert wire.logical_outputs[0].logical_bytes == _ROW_SHARD_TP * _SHARD_ROWS * output_width * _INT32_BYTES
    assert wire.logical_inputs[0].logical_bytes == _SHARD_ROWS * output_width * _INT32_BYTES
    assert wire.semantics.present and isinstance(wire.semantics.value, CollectiveSemantics)
    assert wire.semantics.value.collective_kind == "allgather"
    assert wire.semantics.value.comm_domain == "tp"
    assert wire.sharding.group_axis.present and wire.sharding.group_axis.value.value == "tp"
    assert wire.sharding.comm_group_size == Slot.of(_ROW_SHARD_TP)
    assert wire.sharding.assembled_shape == Slot.of((_ROW_SHARD_TP * _SHARD_ROWS, output_width))

    # Verify both pure SSA nodes lower cleanly through compile_logical_program and validate executable ABIs.
    case = compose_case("glm-5.3-flash", _A3, options={
        "layers": _LAYERS_4, "tp": _TP_2, "ep": _EP_2, "dp": 1,
        "quant": "w8a8", "kv_cache_dtype": "bf16", "sp": False,
        "graph_capture_mode": "none", "admission_mode": _PROBE,
    })
    spine = CanonicalOriginSpine(case)
    req = StepRequest("decode", 1, _DECODE_CONTEXT, _DECODE_BATCH, scope="subgraph", admission_mode=_PROBE)
    env = spine.resolve_environment(req)
    standalone_cast = replace(
        cast_node, data_deps=(), control_deps=(), input_producers=(), is_component_exit=True,
    )
    standalone_wire = replace(
        wire, data_deps=(), control_deps=(), input_producers=(), is_component_exit=True,
    )
    cast_out = standalone_cast.logical_outputs[0]
    wire_out = standalone_wire.logical_outputs[0]
    ledger = replace(
        derive_source_obligation_ledger(
            case.model.name, StepBoundary("decode", 1, _DECODE_CONTEXT, _DECODE_BATCH, "subgraph"), (),
        ),
        published_exits=(
            PublishedExitObligation(
                NodeId("replica0.cast.exit"), PortName(cast_out.name), cast_out.dtype, cast_out.shape,
            ),
            PublishedExitObligation(
                NodeId("replica0.wire.exit"), PortName(wire_out.name), wire_out.dtype, wire_out.shape,
            ),
        ),
    )
    verified = spine.admit_logical_nodes(
        req,
        ((0, (standalone_cast, standalone_wire)),),
        environment=env,
        ledger=Slot.of(ledger),
        published_outputs=(
            ((0, standalone_cast.op_id), cast_out.name, "replica0.cast.exit", cast_out.name, cast_out.shape),
            ((0, standalone_wire.op_id), wire_out.name, "replica0.wire.exit", wire_out.name, wire_out.shape),
        ),
    )
    compiled_plan = spine.compile_logical_program(verified, environment=env, request=req)
    compiled_by_id = {kernel.occurrence_key[-1]: kernel for kernel in compiled_plan.kernels_by_rank[0][1]}
    cast_kernel = compiled_by_id[cast_node.op_id]
    assert cast_kernel.abi_binding.aclnn_symbol == symbols.Cast
    assert isinstance(cast_kernel.spec, VectorNormKernelSpec)
    assert cast_kernel.spec.variant == "ssa"
    wire_kernel = compiled_by_id[wire.op_id]
    assert isinstance(wire_kernel.spec, CollectiveKernelSpec)
    assert wire_kernel.spec.collective == "allgather"
    assert wire_kernel.spec.comm_axis == "tp"

    assert _logical_role("draft") == "draft"
    assert _logical_role("verify") == "verify"
    assert _logical_role("decode") == "decode"
    with pytest.raises(ModelingError):
        _logical_role("not_a_phase")


def test_indexer_call_contracts_msa_migrates_output_layout_and_honestly_retains_opspec() -> None:
    (v1_unaligned,) = make_op_logical(
        SparseIndexerContract(
            query_tokens=_MSA_QUERY_TOKENS, scanned_rows=_MSA_UNALIGNED_ROWS,
            index_heads=_INDEX_HEADS, index_dim=_INDEX_DIM, block_size=1,
            fused_topk=False, has_head_weights=False, abi=MSA_ABI,
        ),
        op_id="s0.l0.msa_v1",
    )
    assert not v1_unaligned.ports.output_shape.present
    assert v1_unaligned.ports.output_layout.present
    expected_padded = (_INDEX_HEADS, _MSA_QUERY_TOKENS, _MSA_ALIGNED_STRIDE)
    expected_logical = (_INDEX_HEADS, _MSA_QUERY_TOKENS, _MSA_UNALIGNED_ROWS)
    assert v1_unaligned.ports.output_layout.value == TensorLayoutDeclaration(
        shape=Slot.of(expected_padded), storage_shape=Slot.of(expected_padded),
    )
    assert v1_unaligned.logical_outputs[0].shape == expected_logical
    v1_vals = produced_values_logical(v1_unaligned)
    assert len(v1_vals) == 1
    assert v1_vals[0]["dtype"] == "fp32"
    assert tuple(v1_vals[0]["logical_shape"]) == expected_padded
    assert tuple(v1_vals[0]["storage_shape"]) == expected_padded
    assert v1_vals[0]["write_bytes"] == float(_INDEX_HEADS * _MSA_QUERY_TOKENS * _MSA_ALIGNED_STRIDE * _FP32_BYTES)
    assert v1_vals[0]["declared_bytes"] == float(_INDEX_HEADS * _MSA_QUERY_TOKENS * _MSA_UNALIGNED_ROWS * _FP32_BYTES)
    assert v1_vals[0]["storage_bytes"] == float(_INDEX_HEADS * _MSA_QUERY_TOKENS * _MSA_ALIGNED_STRIDE * _FP32_BYTES)

    (v2_indices,) = make_op_logical(
        SparseIndexerContract(
            query_tokens=_MSA_QUERY_TOKENS, scanned_rows=_MSA_SCANNED_ROWS,
            index_heads=_INDEX_HEADS, index_dim=_INDEX_DIM, topk_items=_MSA_TOPK,
            return_choice=1, has_head_weights=False, abi=MSA_V2_ABI,
        ),
        op_id="s0.l0.msa_v2_idx",
    )
    assert not v2_indices.ports.output_shape.present
    assert v2_indices.ports.output_layout.present
    idx_shape = (_INDEX_HEADS, _MSA_QUERY_TOKENS, _MSA_TOPK)
    assert v2_indices.ports.output_layout.value.shape == Slot.of(idx_shape)
    assert v2_indices.ports.output_layout.value.storage_shape == Slot.of(idx_shape)
    v2_idx_vals = produced_values_logical(v2_indices)
    assert len(v2_idx_vals) == 1
    assert v2_idx_vals[0]["dtype"] == "int32"
    assert tuple(v2_idx_vals[0]["logical_shape"]) == idx_shape
    assert tuple(v2_idx_vals[0]["storage_shape"]) == idx_shape

    (v2_values,) = make_op_logical(
        SparseIndexerContract(
            query_tokens=_MSA_QUERY_TOKENS, scanned_rows=_MSA_SCANNED_ROWS,
            index_heads=_INDEX_HEADS, index_dim=_INDEX_DIM, topk_items=_MSA_TOPK,
            return_choice=MSA_RETURN_INDICES_VALUES, has_head_weights=False, abi=MSA_V2_ABI,
        ),
        op_id="s0.l0.msa_v2_vals",
    )
    assert not v2_values.ports.output_shape.present
    assert v2_values.ports.output_layout.present
    assert len(v2_values.ports.tensor_outputs) == 1
    assert v2_values.ports.tensor_outputs[0].layout == v2_values.ports.output_layout
    v2_val_out = produced_values_logical(v2_values)
    assert len(v2_val_out) == 1
    assert (v2_val_out[0]["output"], v2_val_out[0]["dtype"]) == ("values", "fp32")
    assert tuple(v2_val_out[0]["logical_shape"]) == idx_shape
    assert tuple(v2_val_out[0]["storage_shape"]) == idx_shape


def _run_sharded_selection(
    *, index_dtype: str, index_scale: str, folded_candidates: bool = False,
) -> LogicalOpNode:
    base = load_model("deepseek-v3.2")
    quant = QuantSpec(
        "W8A8", weight_format="int8", activation_format="int8", expert_weight_format="int8",
        kv_dtype="int8", index_dtype=index_dtype, index_scale_dtype=index_scale,
    )
    model = replace(
        base, layers=1, layer_plans=LayerSequence.from_layers((base.layer_plans[0],)), quant=Slot.of(quant),
    )
    plan = model.layer_plans[0]
    dtype = index_arithmetic_dtype(model, quant, plan=plan, phase="decode")
    dtype_code = DTypeCode(dtype)
    elem_bytes = 1 if dtype == "int8" else _BF16_BYTES
    views = (RequestView("req0", 1, _INDEX_DIM, True, "decode"),)
    query_shape = (1, plan.index_heads, plan.index_dim)
    query_ports = OpPortContract(tensor_outputs=(
        TensorGeometry(PortName("payload"), Slot.of(dtype_code), Slot.of(query_shape)),
    ))
    query = LogicalOpNode(
        op_id="s0.l0.index_query", semantic_kind="vector", layer_idx=plan.index, role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("payload", query_shape, dtype_code, plan.index_heads * plan.index_dim * elem_bytes),),
        data_deps=(), control_deps=(), quant_role="vector", ports=query_ports,
        stage=0, requests=("req0",),
    )
    weights = LogicalOpNode(
        op_id="s0.l0.index_weights", semantic_kind="vector", layer_idx=plan.index, role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", (1, plan.index_heads), DTypeCode.BF16, plan.index_heads * _BF16_BYTES),),
        data_deps=(), control_deps=(), quant_role="vector",
        stage=0, requests=("req0",),
    )
    key = LogicalOpNode(
        op_id="s0.l0.index_store", semantic_kind="vector", layer_idx=plan.index, role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", (1, plan.index_dim), dtype_code, plan.index_dim * elem_bytes),),
        data_deps=(), control_deps=(), quant_role="vector",
        stage=0, requests=("req0",),
    )
    emitted, _, op_id, _ = build_semantic_index_selection_logical(
        (query, weights, key),
        prefix="s0.l0", stage=0, layer=plan.index, requests=("req0",), phase="decode",
        deps=(query.op_id, weights.op_id, key.op_id), views=views, plan=plan, model=model, quant=quant,
        parallel=ParallelSpec(), shard=1,
        runtime=Software(stack_context=RuntimeStackContext(target_arch="A5")),
        score_rows=float(views[0].kv_len), folded_candidates=folded_candidates,
    )
    return next(node for node in emitted if node.op_id == op_id)


@pytest.mark.parametrize(("index_dtype", "index_scale", "folded", "expected_score_dtype"), [
    ("bf16", "none", False, "fp32"),
    ("int8", "fp16", False, "bf16"),
    ("int8", "fp16", True, "bf16"),
])
def test_mla_indexer_selection_retires_legacy_output_shape(
    index_dtype: str, index_scale: str, folded: bool, expected_score_dtype: str,
) -> None:
    op = _run_sharded_selection(
        index_dtype=index_dtype, index_scale=index_scale, folded_candidates=folded,
    )
    assert not op.ports.output_shape.present
    assert op.ports.primary_output == Slot.of(PortName("sparse_indices"))
    assert tuple(port.port.value for port in op.ports.tensor_outputs) == (
        "sparse_indices", "candidate_scores",
    )
    values = produced_values_logical(op)
    assert len(values) == 2
    assert (values[0]["output"], values[0]["dtype"]) == ("sparse_indices", "int32")
    assert (values[1]["output"], values[1]["dtype"]) == ("candidate_scores", expected_score_dtype)
    assert tuple(values[0]["logical_shape"]) == tuple(values[1]["logical_shape"])


@pytest.mark.parametrize("index_dtype", ["bf16", "int8"])
def test_live_kimi_k31_dcp2_sharded_indexer_has_no_legacy_output_shape(index_dtype: str) -> None:
    case = compose_case("kimi-k3.1", _A5, options={
        "admission_mode": _PROBE, "layers": _LAYERS_4, "tp": _TP_2, "dp": 1,
        "ep": _EP_2, "dcp": _DCP_2, "sp": False, "enable_force_eplb": False,
        "indexer_kv_dtype": index_dtype, "enable_sfa_dcp_sharded_indexer": True,
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(
        StepRequest("decode", 1, _KIMI_CONTEXT, _KIMI_BATCH, scope="model", admission_mode=_PROBE),
    )
    indexer_nodes = [
        node for node in invocation.logical_graph.nodes_by_rank[0][1]
        if node.op_id.endswith((".index_lightning", ".index_quant_lightning"))
    ]
    assert indexer_nodes
    for node in indexer_nodes:
        assert not node.ports.output_shape.present
        assert tuple(port.port.value for port in node.ports.tensor_outputs) == (
            "sparse_indices", "candidate_scores",
        )
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    conservation = plan.verify_work_conservation()
    assert conservation.present and conservation.value.is_clean
