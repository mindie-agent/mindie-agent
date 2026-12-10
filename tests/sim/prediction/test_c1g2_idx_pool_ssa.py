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
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver
from mindie_agent.sim.hub.lowering import _compile_rank, _rank_inputs, logical_nodes
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics, VectorSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.frontend.indexer_call_contracts import (
    MSA_ABI,
    MSA_RETURN_INDICES_VALUES,
    MSA_V2_ABI,
    SparseIndexerContract,
    make_op,
)
from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import index_arithmetic_dtype
from mindie_agent.sim.prediction.frontend.mla_indexer_selection import semantic_index_selection
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import _MlaBuilder
from mindie_agent.sim.prediction.frontend.native_index_pool_builders import (
    _logical_role,
    prepare_model,
    producer,
    selection,
)
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerSequence, QuantSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import StackValue
from mindie_agent.sim.schema.step import RankOps, StepRequest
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
    ops_by_suffix = {
        op.op_id.rsplit(".", 1)[-1]: op
        for op in invocation.graphs[0]
        if op.op_id.startswith("s0.l3.")
    }

    gather = ops_by_suffix["cann_keypool_state_gather"]
    assert not gather.ports.output_shape.present
    assert tuple(port.port.value for port in gather.ports.tensor_inputs) == ("self", "index")
    assert tuple(port.port.value for port in gather.ports.tensor_outputs) == ("out",)
    assert gather.semantics.present and isinstance(gather.semantics.value, VectorSemantics)
    gather_vals = produced_values(gather)
    assert len(gather_vals) == 1 and gather_vals[0]["dtype"] == "fp32"

    key_pool = ops_by_suffix["cann_key_pool"]
    assert not key_pool.ports.output_shape.present
    assert tuple(port.port.value for port in key_pool.ports.tensor_outputs) == ("output",)
    assert len(key_pool.local_shape) == 3
    key_pool_vals = produced_values(key_pool)
    assert len(key_pool_vals) == 1 and key_pool_vals[0]["dtype"] == "bf16"

    prep = ops_by_suffix["cann_keypool_nonempty_inputs"]
    assert not prep.ports.output_shape.present
    assert tuple(port.port.value for port in prep.ports.tensor_outputs) == ("output", "nonempty_indices")
    assert prep.semantics.present and isinstance(prep.semantics.value, VectorSemantics)

    scorer = ops_by_suffix["cann_pool_key_indexer"]
    assert not scorer.ports.output_shape.present
    assert tuple(port.port.value for port in scorer.ports.tensor_outputs) == ("output",)
    scorer_vals = produced_values(scorer)
    assert len(scorer_vals) == 1 and scorer_vals[0]["dtype"] == "int32"

    packed = ops_by_suffix["index_topk"]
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
    builder = _MlaBuilder("s0.l3", plan, 0, views, prepared_model, "decode")
    hidden = builder.work("norm1", (), (padded_tokens, prepared_model.hidden_size), dtype="bf16")
    query = builder.work("index_q", (hidden,), (padded_tokens, plan.index_heads, plan.index_dim), dtype="bf16")
    weights = builder.work("index_weights", (hidden,), (padded_tokens, plan.index_heads), dtype="bf16")

    cache_id, _ = producer(
        builder, source=hidden, views=views, plan=plan, model=prepared_model,
        quant=quant, padded_tokens=padded_tokens,
    )
    cast_op = next(op for op in builder.ops if op.recipe == "cann_keypool_rollback_gate_fp32")
    rows = len(views) * _ROLLBACK_Q_LEN
    width = plan.index_dim
    assert cast_op.family == "cast"
    assert cast_op.dtype == "fp32"
    assert cast_op.local_shape == (rows, width)
    assert cast_op.mte2_bytes == float(rows * width * _BF16_BYTES)
    assert cast_op.mte3_bytes == float(rows * width * _FP32_BYTES)
    assert cast_op.hbm_bytes == float(rows * width * (_BF16_BYTES + _FP32_BYTES))
    assert cast_op.vector_ops == float(rows * width)
    assert cast_op.semantics.present and isinstance(cast_op.semantics.value, VectorSemantics)
    assert tuple(port.port.value for port in cast_op.ports.tensor_inputs) == ("x",)
    assert tuple(port.port.value for port in cast_op.ports.tensor_outputs) == ("output",)

    selection(
        builder, query=query, weights=weights, cache=cache_id, views=views,
        plan=plan, quant=quant, padded_tokens=padded_tokens,
        runtime=runtime, shard_sizes=(_SHARD_ROWS, _SHARD_ROWS),
        physical_rank=0, return_value=True,
    )
    scorer = next(op for op in builder.ops if op.recipe == "cann_pool_key_indexer")
    assert not scorer.ports.output_shape.present
    assert tuple(port.port.value for port in scorer.ports.tensor_outputs) == ("output", "sparse_values")

    wire = next(op for op in builder.ops if op.op_id.endswith(".index_kpool_row_shard_gather"))
    output_width = plan.index_topk + (plan.index_kpool - 1)
    assert wire.family == "allgather"
    assert wire.local_shape == (_ROW_SHARD_TP * _SHARD_ROWS, output_width)
    assert wire.link_bytes == float(_SHARD_ROWS * output_width * _INT32_BYTES)
    assert wire.semantics.present and isinstance(wire.semantics.value, CollectiveSemantics)
    assert wire.semantics.value.collective_kind == "allgather"
    assert wire.semantics.value.comm_domain == "tp"
    assert wire.sharding.group_axis.present and wire.sharding.group_axis.value.value == "tp"
    assert wire.sharding.comm_group_size == Slot.of(_ROW_SHARD_TP)
    assert wire.sharding.assembled_shape == Slot.of((_ROW_SHARD_TP * _SHARD_ROWS, output_width))

    # Verify both SSA ops lower cleanly through CanonicalOriginSpine and validate executable ABIs.
    case = compose_case("glm-5.3-flash", _A3, options={
        "layers": _LAYERS_4, "tp": _TP_2, "ep": _EP_2, "dp": 1,
        "quant": "w8a8", "kv_cache_dtype": "bf16", "sp": False,
        "graph_capture_mode": "none", "admission_mode": _PROBE,
    })
    spine = CanonicalOriginSpine(case)
    req = StepRequest("decode", 1, _DECODE_CONTEXT, _DECODE_BATCH, scope="model", admission_mode=_PROBE)
    env = spine.resolve_environment(req)
    inv = spine.resolve_invocation(req, environment=env)
    standalone_cast = replace(cast_op, deps=())
    standalone_wire = replace(wire, deps=())
    pair = (standalone_cast, standalone_wire)
    nodes = tuple(logical_nodes(pair, "decode", inv.logical_graph.checkpoint_quant.cache_state_abi))
    entry = RankOps(0, pair)
    topo = Topology(inv.base.case.machine, inv.base.case.runtime.parallel)
    compiled = _compile_rank(
        entry, nodes, env.hardware, env.stack_policy, env.abi_snapshot,
        DefaultAbiCapabilityResolver(leaf_registry=spine.leaf_registry),
        inv.logical_graph, topo, Slot.of(env.feature_plan), inv.base.case,
        inv.graphs.request_views[0], prepared=_rank_inputs(entry), prepared_replica=0,
    )
    compiled_by_id = {kernel.occurrence_key[-1]: kernel for kernel in compiled}
    cast_kernel = compiled_by_id[cast_op.op_id]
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
    v1_unaligned = make_op(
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
    # Path B honest retention: heterogeneous logical vs 16-aligned padded score stride.
    assert v1_unaligned.semantic_shape == v1_unaligned.local_shape == expected_logical
    assert v1_unaligned.padded_shape == v1_unaligned.launch_shape == expected_padded
    v1_vals = produced_values(v1_unaligned)
    assert len(v1_vals) == 1
    assert v1_vals[0]["dtype"] == "fp32"
    assert tuple(v1_vals[0]["logical_shape"]) == expected_padded
    assert tuple(v1_vals[0]["storage_shape"]) == expected_padded
    assert v1_vals[0]["write_bytes"] == float(_INDEX_HEADS * _MSA_QUERY_TOKENS * _MSA_ALIGNED_STRIDE * _FP32_BYTES)

    v2_indices = make_op(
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
    v2_idx_vals = produced_values(v2_indices)
    assert len(v2_idx_vals) == 1
    assert v2_idx_vals[0]["dtype"] == "int32"
    assert tuple(v2_idx_vals[0]["logical_shape"]) == idx_shape
    assert tuple(v2_idx_vals[0]["storage_shape"]) == idx_shape

    v2_values = make_op(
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
    v2_val_out = produced_values(v2_values)
    assert len(v2_val_out) == 1
    assert (v2_val_out[0]["output"], v2_val_out[0]["dtype"]) == ("values", "fp32")
    assert tuple(v2_val_out[0]["logical_shape"]) == idx_shape
    assert tuple(v2_val_out[0]["storage_shape"]) == idx_shape


def _run_sharded_selection(
    *, index_dtype: str, index_scale: str, folded_candidates: bool = False,
) -> OpSpec:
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
    views = (RequestView("req0", 1, _INDEX_DIM, True, "decode"),)
    builder = _MlaBuilder("s0.l0", plan, 0, views, model, "decode")
    query_shape = (1, plan.index_heads, plan.index_dim)
    query_ports = OpPortContract(tensor_outputs=(
        TensorGeometry(PortName("payload"), Slot.of(DTypeCode(dtype)), Slot.of(query_shape)),
    ))
    query = builder.work("index_query", (), query_shape, dtype=dtype, ports=query_ports)
    weights = builder.work("index_weights", (), (1, plan.index_heads), dtype="bf16")
    key = builder.work("index_store", (), (1, plan.index_dim), dtype=dtype)
    op_id = semantic_index_selection(
        builder, deps=(query, weights, key), views=views, plan=plan, model=model, quant=quant,
        parallel=ParallelSpec(), shard=1, prefix=builder.prefix, padded_tokens=1,
        runtime=Software(metadata=(("arch_family", "A5"),)),
        score_rows=float(views[0].kv_len), folded_candidates=folded_candidates,
    )
    return next(op for op in builder.ops if op.op_id == op_id)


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
    values = produced_values(op)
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
    indexer_ops = [
        op for op in invocation.graphs[0]
        if op.op_id.endswith((".index_lightning", ".index_quant_lightning"))
    ]
    assert indexer_ops
    for op in indexer_ops:
        assert not op.ports.output_shape.present
        assert tuple(port.port.value for port in op.ports.tensor_outputs) == (
            "sparse_indices", "candidate_scores",
        )
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    conservation = plan.verify_work_conservation()
    assert conservation.present and conservation.value.is_clean
