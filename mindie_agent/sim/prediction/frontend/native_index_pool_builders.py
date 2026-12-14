# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit native index pooling and selection calls."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, TypedDict

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.catalog.index_pool import pool_selection
from mindie_agent.sim.catalog.ops import compute_dtype_for
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import PoolIndexerParams, SparseIndexerKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, SourceBoundaryKind
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    OpPortContract,
    OpShardingContract,
    PortBindingRecord,
    RankShardSize,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    RequestTokenCount,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    CastConversionSpec,
    OpAlgebraicSemantics,
    RoundingMode,
    SaturationMode,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.index_pool_builders import _selection_for, row_slice
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import (
    index_layer_norm_logical,
)
from mindie_agent.sim.prediction.frontend.native_index_pool_geometry import (
    FP8_INDEX_DTYPES,
    FP32_BYTES,
    INT32_BYTES,
    _apply_pool_prefix_reads_logical,
    _explicit_width,
    _pool_ledger,
    _row_shard,
    resolve_row_shard_rank,
)
from mindie_agent.sim.prediction.frontend.native_index_pool_semantics import (
    KEY_POOL_SYMBOL as _KEY_POOL_SYMBOL,
)
from mindie_agent.sim.prediction.frontend.native_index_pool_semantics import (
    POOL_KEY_INDEXER_SYMBOL as _POOL_KEY_INDEXER_SYMBOL,
)
from mindie_agent.sim.prediction.frontend.native_index_pool_semantics import (
    PREPARE_NONEMPTY_SYMBOL as _PREPARE_NONEMPTY_SYMBOL,
)
from mindie_agent.sim.prediction.frontend.native_index_pool_semantics import (
    build_nonempty_inputs_contract,
    build_pack_indices_contract,
)
from mindie_agent.sim.prediction.frontend.native_index_pool_semantics import (
    indexer_semantics as _indexer_semantics,
)
from mindie_agent.sim.prediction.frontend.native_index_pool_semantics import (
    vector_port as _vector_port,
)
from mindie_agent.sim.prediction.frontend.native_indexer_work import (
    FP32_ELEMENT_BYTES,
    key_pool_work,
    pool_key_indexer_work,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.structure_groups import declare_group
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model_types import NativeKeypoolCallerSpec

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.index_pool import PoolSelection
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.prediction.frontend.native_indexer_work import _KeyPoolLedger
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.operators import Work
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.stack import StackValue
    from mindie_agent.sim.schema.workload import RequestView

_CALLER_ASCEND_CALLER_UPSTREAM = SourceRef("vllm-project/vllm-ascend", "", "", "")
_CALLER_ATTENTION_INDEXER_KPOOL_PY = SourceRef("", "", "vllm_ascend/attention/indexer_kpool.py", "")
IMPLEMENTATION = "ascend_cann_keypool_caller"
FP8_BYTES = int(dtype_bytes("fp8_e4m3"))
INT8_BYTES = int(dtype_bytes("int8"))
FP16_BYTES = int(dtype_bytes("fp16"))
INDEX_POOL_SCALES = 1
SUPPORTED_INDEX_DTYPES = frozenset({"bf16", "int8", *FP8_INDEX_DTYPES})
SUPPORTED_INDEX_SCALES = frozenset({"fp32", "fp16"})
POOL_PROJECTION_CATEGORIES = ("indexer.pool_projection", "indexer.pool_gate")
SUPPORTED_HEAD_WEIGHTS = frozenset({("bf16", "bf16"), ("fp32", "fp32")})
SUPPORTED_PHASES = frozenset({"prefill", "decode", "draft"})
POOL_KEY_RECIPE = "cann_pool_key_indexer"
KEY_POOL_RECIPE = "cann_key_pool"
BLOCK_TABLE_ROW = 128
DEFAULT_MAX_MODEL_LEN = 32768
POOL_PROJECTION_FLOPS = 4
_POOL_STATE_COPIES = 2


def _logical_role(phase: str) -> LogicalRole:
    if phase == "draft":
        return "draft"
    if phase == "verify":
        return "verify"
    return op_enums.parse_step_phase(phase)


def _source_record() -> dict[str, JsonValue]:
    return {
        "repository": _CALLER_ASCEND_CALLER_UPSTREAM.repository,
        "revision": "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
        "path": _CALLER_ATTENTION_INDEXER_KPOOL_PY.relative_path,
        "sha256": "c7268fa24836f3ef33f9fb626ece9430c6c752a596e3bc07d230de5e9fb99e9b",
        "lines": "44-106,168-200,315-367,935-950,1112-1150",
        "adapters": {
            "cann_keypool.py": "5deb787e94c4b31f5246747778b2bbe3a9c69447b2ca9701c90b500c0da94696",
            "glm5_next_cann_keypool.py": "b02108fc0ac4e5ec77828abd2f69811511ee226ee90894500943d2175c2b4dd6",
            "prepare_nonempty_keypool_inputs.py": "1864a2affc64dee1f033aeae7ce92d9159948ee3b6bb80b6fa81c739b9745184",
        },
        "row_shard": {"path": _CALLER_ATTENTION_INDEXER_KPOOL_PY.relative_path,
                      "scope": "configured_caller_and_cost_balanced_TP_exchange"},
        "scope": "native_caller_contract; installed_binary_and_core_schedule_unbound",
    }


_NATIVE_SOURCE = DeclarationSource(
    IMPLEMENTATION,
    repository=_CALLER_ASCEND_CALLER_UPSTREAM.repository,
    revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    path=_CALLER_ATTENTION_INDEXER_KPOOL_PY.relative_path,
    sha256="c7268fa24836f3ef33f9fb626ece9430c6c752a596e3bc07d230de5e9fb99e9b",
)


class _BuilderContext(TypedDict):
    phase: str
    stage: int
    layer: int
    requests: tuple[str, ...]


class _KeyPoolBinding(Protocol):
    @property
    def options(self) -> Mapping[str, StackValue]: ...


def prepare_model(model: ModelSpec, runtime: Software, binding: _KeyPoolBinding) -> ModelSpec:
    from mindie_agent.sim.prediction.frontend.draft_builders import declare_keypool_mtp_cache

    options = binding.options
    pools = [p.index_kpool for p in model.layer_plans if p.index_kpool > 1]
    if not pools:
        raise ModelingError("native_keypool_requires_pooled_index_layers")
    capacity = options.get("tail_capacity", max(pools))
    columns = options.get("block_table_columns", math.ceil(runtime.max_model_len / BLOCK_TABLE_ROW))
    if not isinstance(capacity, int) or capacity < max(pools) or not isinstance(columns, int) or columns < 1:
        raise ModelingError("native_keypool_requires_positive_table_and_tail_capacity_at_least_pool")
    _explicit_width(options, runtime)
    caller_spec = NativeKeypoolCallerSpec(tail_capacity=capacity, enabled=True)
    cache_policy = replace(model.cache_policy, native_keypool_caller=Slot.of(caller_spec))
    native_format = model.quant.value.native_format
    dtype_bytes(native_format)
    explicit = dict(model.quant.value.category_overrides)

    def declared(category: str) -> bool:
        names = category.split(".")
        return any(".".join(names[:index + 1]) in explicit for index in range(len(names)))

    additions = tuple(
        (category, (("weight_format", native_format), ("activation_format", native_format)))
        for category in POOL_PROJECTION_CATEGORIES if not declared(category)
    )
    quant = (
        replace(model.quant.value, category_overrides=(*model.quant.value.category_overrides, *additions))
        if additions else model.quant.value
    )
    return declare_keypool_mtp_cache(replace(model, quant=Slot.of(quant), cache_policy=cache_policy))


def _supported(views: Sequence[RequestView], plan: LayerPlan, model: ModelSpec, quant: QuantSpec) -> bool:
    """Native causal TND scorer with BF16 projections and the declared cache dtype."""
    from mindie_agent.sim.catalog.quant import projection_quant
    resolved = projection_quant(quant, plan)
    weights = compute_dtype_for(resolved, "indexer.weights")
    return bool(
        plan.index_kpool_compress and plan.index_kpool > 1
        and plan.index_input == "hidden" and not plan.compress_ratio and not plan.qk_rope_head_dim
        and model.activation_dtype == "bf16" and resolved.index_dtype in SUPPORTED_INDEX_DTYPES
        and (resolved.index_dtype not in FP8_INDEX_DTYPES | {"int8"}
             or resolved.index_scale_dtype in SUPPORTED_INDEX_SCALES)
        and all(v.phase in SUPPORTED_PHASES and v.q_len >= 1 for v in views)
        and weights in SUPPORTED_HEAD_WEIGHTS
    )


def supported(*, views: Sequence[RequestView], plan: LayerPlan, model: ModelSpec, quant: QuantSpec) -> bool:
    """Public preflight for the native caller's declared call domain."""
    return _supported(views, plan, model, quant)


def _contract_from(
    model: ModelSpec, builder_quant: QuantSpec, views: Sequence[RequestView], plan: LayerPlan,
) -> NativeKeypoolCallerSpec:
    if not _supported(views, plan, model, builder_quant):
        raise ModelingError("native_keypool_caller_requires_bf16_nope_decode_and_declared_head_weights")
    entry = model.cache_policy.native_keypool_caller
    if not entry.present:
        raise KeyError("native_keypool_caller")
    return entry.value


def _pooled_scale_bytes(quant: QuantSpec) -> int:
    """Declared scale bytes of one quantized pool row (FP32 for FP8, FP16 for INT8, or none)."""
    if quant.index_dtype not in FP8_INDEX_DTYPES | {"int8"} or str(quant.index_scale_dtype) in {"", "none"}:
        return 0
    return INDEX_POOL_SCALES * (FP16_BYTES if str(quant.index_scale_dtype) == "fp16" else FP32_BYTES)


def _pooled_row_bytes(quant: QuantSpec, width: int) -> int:
    """One quantized pool row: payload plus its declared group scale."""
    if quant.index_dtype in FP8_INDEX_DTYPES:
        return width * FP8_BYTES + _pooled_scale_bytes(quant)
    if quant.index_dtype == "int8":
        return width * INT8_BYTES + _pooled_scale_bytes(quant)
    return width * int(dtype_bytes(quant.index_dtype))


def _emit_native_node_logical(
    *, prefix: str, common: _BuilderContext, name: str, deps: Sequence[str], shape: tuple[int, ...],
    family: str, dtype: str, ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT, source_boundary: SourceBoundaryKind = "",
) -> LogicalOpNode:
    dt = parse_dtype_code(canonical_format(dtype))
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=common["layer"], role=_logical_role(common["phase"]), stage=common["stage"], requests=common["requests"])
    ssa.native_vector(
        (), family=OpFamilyId(family), output_dtype=Slot.of(dt),
        native_call=Slot.of(NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(dt), Slot.of(shape)),))),
        extra_deps=tuple(NodeId(dep) for dep in deps), name=name,
    )
    (node,) = ssa.emit_logical_nodes()
    return replace(node, data_deps=tuple(deps), ports=ports, execution=execution, semantics=semantics, source_boundary=source_boundary)


def _res(resources: Mapping[str, float], key: str) -> float:
    if key in resources:
        return resources[key]
    return 0.0


def _planned_logical(
    *, prefix: str, common: _BuilderContext, name: str, deps: Sequence[str],
    shape: tuple[int, ...], work: Work, kernel: str, family: str, dtype: str,
    execution: OpExecutionContract, output: TensorGeometry,
    extra_outputs: tuple[TensorGeometry, ...] = (),
    input_bindings: Slot[tuple[PortBindingRecord, ...]] = EMPTY_SLOT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
) -> LogicalOpNode:
    """Emit one pure SSA native kernel ``LogicalOpNode`` bound to ``ResourceWorkTerms``."""
    symbol, res = SymbolName(kernel), work.resources
    work_terms = ResourceWorkTerms(
        aiv_ops=_res(res, "vector"), mte1_bytes=_res(res, "mte1"),
        mte2_aic_bytes=_res(res, "mte2"), mte3_bytes=_res(res, "mte3"),
        fixpipe_bytes=_res(res, "fixpipe"), l2_bytes=_res(res, "l2"),
    )
    return _emit_native_node_logical(
        prefix=prefix, common=common, name=name, deps=deps, shape=shape, family=family, dtype=dtype,
        ports=OpPortContract(input_bindings=input_bindings, tensor_outputs=(output, *extra_outputs)),
        execution=replace(execution, lowering=replace(
            execution.lowering, kernel=Slot.of(symbol), native_kind=Slot.of(symbol), resource_work=Slot.of(work_terms),
        )),
        semantics=semantics, source_boundary="kernel",
    )


def _keypool_ledger(
    views: Sequence[RequestView], plan: LayerPlan, model: ModelSpec, count: int,
) -> tuple[tuple[PoolSelection, ...], _KeyPoolLedger]:
    live_views = tuple(v for v in views if not v.padding and int(v.q_len) > 0)
    geometry = tuple(pool_selection(
        v.q_len, v.context, plan.index_topk, plan.index_kpool,
        always_select_tail=plan.index_kpool_always_select_tail) for v in live_views)
    query_lengths = tuple(int(v.q_len) for v in live_views)
    completed_by_request = tuple(int(g.completed_pools) for g in geometry)
    width = plan.index_dim
    act_bytes = dtype_bytes(model.activation_dtype)
    return geometry, {
        "batch": len(live_views), "steps": max(query_lengths, default=0),
        "query_lengths": query_lengths, "contexts_by_request": tuple(int(v.context) for v in live_views),
        "completed_pools_by_request": completed_by_request, "pool_size": plan.index_kpool,
        "width": width, "completed_pools": sum(completed_by_request),
        "projection_flops": float(POOL_PROJECTION_FLOPS) * count * width * model.hidden_size,
        "hidden_bytes": float(count) * model.hidden_size * act_bytes,
        "weight_bytes": 2.0 * width * model.hidden_size * act_bytes,
        "projection_output_bytes": 2.0 * float(count) * width * FP32_BYTES,
    }


def _producer_logical(
    *, prefix: str, common: _BuilderContext, model: ModelSpec, builder_quant: QuantSpec,
    source: str, views: Sequence[RequestView], plan: LayerPlan, quant: QuantSpec, padded_tokens: int,
) -> tuple[tuple[LogicalOpNode, ...], str, Work, _KeyPoolLedger, int, int, int]:
    """Emit pure SSA native KeyPool producer ``LogicalOpNode``s."""
    declaration = _contract_from(model, builder_quant, views, plan)
    count, width, pool, batch = padded_tokens, plan.index_dim, plan.index_kpool, len(views)
    _, ledger = _keypool_ledger(views, plan, model, count)
    tail_capacity = declaration.tail_capacity if declaration.tail_capacity > 0 else pool
    completed = ledger["completed_pools"]
    capacity = min(count, count // pool + batch)
    valid_views = tuple(v for v in views if not v.padding and int(v.q_len) > 0)
    common_exec = OpExecutionContract(
        attention=OpAttentionContract(
            compress_ratio=Slot.of(pool), query_rows=Slot.of(sum(v.q_len for v in valid_views)),
            physical_query_rows=Slot.of(count),
            sequences=tuple(SequenceLengthPair(v.q_len, v.context) for v in valid_views),
        ),
        lowering=OpLoweringContract(implementation=Slot.of(IMPLEMENTATION), native_source=Slot.of(_NATIVE_SOURCE)),
        token_work=OpTokenWorkContract(payload_rows=Slot.of(completed)),
    )
    nodes: list[LogicalOpNode] = []
    gather_shape = (batch, pool, _POOL_STATE_COPIES * width)
    state_shape = (1 + _POOL_STATE_COPIES * batch, pool, _POOL_STATE_COPIES * width)
    gather_ports = OpPortContract(
        tensor_inputs=(TensorGeometry(PortName("self"), Slot.of(DTypeCode.FP32), Slot.of(state_shape)), TensorGeometry(PortName("index"), Slot.of(DTypeCode.INT64), Slot.of(gather_shape))),
        tensor_outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of(gather_shape)),),
    )
    gather_semantics = VectorSemantics(
        inputs=((PortName("self"), _vector_port("self", "fp32", state_shape)), (PortName("index"), _vector_port("index", "int64", gather_shape))),
        terms=(VectorTermBinding("out", "indexed_move", "gather", ("self", "index"), gather_shape, DTypeCode.FP32),),
        outputs=((PortName("out"), _vector_port("out", "fp32", gather_shape)),), independent_rows=0,
    )
    gather_node = _emit_native_node_logical(
        prefix=prefix, common=common, name="cann_keypool_state_gather", deps=(source,),
        shape=gather_shape, family="copy", dtype="fp32", ports=gather_ports,
        execution=replace(common_exec, kernels=Slot.of(KernelExecutionDeclarations(
            state_shape=Slot.of(state_shape),
            workspace_bytes=Slot.of(float((1 + _POOL_STATE_COPIES * batch) * pool * _POOL_STATE_COPIES * width * FP32_ELEMENT_BYTES)),
        ))),
        semantics=Slot.of(gather_semantics),
    )
    nodes.append(gather_node)
    work: Work = key_pool_work(ledger)
    keypool_out = TensorGeometry(PortName("output"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((capacity, width)))
    keypool_call = NativeCallDeclaration(
        abi_id=Slot.of(_KEY_POOL_SYMBOL), caller=Slot.of(_KEY_POOL_SYMBOL), source=Slot.of(_NATIVE_SOURCE),
        inputs=(TensorGeometry(PortName("hidden"), Slot.of(DTypeCode.BF16), Slot.of((count, model.hidden_size)), producer=Slot.of(NodeId(source))),
                TensorGeometry(PortName("state"), Slot.of(DTypeCode.FP32), Slot.of(gather_shape), producer=Slot.of(NodeId(gather_node.op_id)))),
        outputs=(keypool_out,), native_kinds=(_KEY_POOL_SYMBOL,),
    )
    pooled_node = _planned_logical(
        prefix=prefix, common=common, name=KEY_POOL_RECIPE, deps=(source, gather_node.op_id),
        shape=(count, width, model.hidden_size), work=work, kernel=_KEY_POOL_SYMBOL, family="key_pool", dtype="bf16",
        execution=replace(common_exec, lowering=replace(common_exec.lowering, native_call=Slot.of(keypool_call))),
        input_bindings=Slot.of((PortBindingRecord(NodeId(source), PortName("output")),)), output=keypool_out,
        semantics=Slot.of(_indexer_semantics(plan=plan, quant=quant, heads=plan.index_heads, width=width, topk=plan.index_topk)),
    )
    nodes.append(pooled_node)
    deps: tuple[str, ...] = (pooled_node.op_id,)
    if tail_capacity > pool:
        retained_width = min(tail_capacity, max(v.q_len for v in views))
        rows = batch * retained_width
        gathered_node = _emit_native_node_logical(prefix=prefix, common=common, name="cann_keypool_retained_hidden", deps=(pooled_node.op_id, source), shape=(rows, model.hidden_size), family="copy", dtype="bf16", execution=common_exec)
        nodes.append(gathered_node)
        outputs: list[str] = []
        for name in ("key", "gate"):
            proj_node = _emit_native_node_logical(
                prefix=prefix, common=common, name="cann_keypool_rollback_" + name, deps=(gathered_node.op_id,),
                shape=(rows, width, model.hidden_size), family="gemm", dtype="bf16", execution=common_exec,
                ports=OpPortContract(tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((rows, width))),)),
            )
            nodes.append(proj_node)
            if name == "key":
                (norm_node,) = index_layer_norm_logical(prefix=prefix, model=model, stage=common["stage"], layer=common["layer"], requests=common["requests"], phase=common["phase"], source=proj_node.op_id, rows=rows, width=width, native=False, explicit_fp32_wrapper=True)
                nodes.append(norm_node)
                outputs.append(norm_node.op_id)
            else:
                ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=common["layer"], role=_logical_role(common["phase"]), stage=common["stage"], requests=common["requests"])
                gate_in = ssa.input("x", (rows, width), DTypeCode.BF16, producer=NodeId(proj_node.op_id))
                cast_term = VectorTermBinding("out", "cast", "convert", ("x",), (rows, width), DTypeCode.BF16, conversion=Slot.of(CastConversionSpec(DTypeCode.BF16, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)))
                ssa.vector_ssa((cast_term,), ((PortName("x"), gate_in),), name="cann_keypool_rollback_" + name + "_fp32", family=OpFamilyId("cast"))
                (cast_node,) = ssa.emit_logical_nodes()
                nodes.append(replace(cast_node, execution=common_exec))
                outputs.append(cast_node.op_id)
        deps = (pooled_node.op_id, outputs[0], outputs[1]) if outputs[0] else (pooled_node.op_id,)
        valid_tail_rows = sum(min(v.q_len, retained_width) for v in views)
    else:
        rows, valid_tail_rows = batch * pool, sum((v.context + v.q_len) % pool for v in views)
    pooled_row = _pooled_row_bytes(quant, width)
    pooled_cache = TensorGeometry(PortName("pooled_cache"), Slot.of(DTypeCode(quant.index_dtype)), Slot.of((capacity, width)))
    key_cache = TensorGeometry(PortName("key_cache"), Slot.of(DTypeCode.BF16), Slot.of((rows, width)))
    cache_ports = OpPortContract(
        tensor_inputs=(TensorGeometry(PortName("keys"), Slot.of(DTypeCode.BF16), Slot.of((capacity, width)), producer=Slot.of(NodeId(pooled_node.op_id)), producer_port=Slot.of(PortName("output"))),
                       TensorGeometry(PortName("slots"), Slot.of(DTypeCode.INT32), Slot.of((capacity,)))),
        tensor_outputs=(pooled_cache, key_cache),
    )
    symbol = "_write_keypool_caches_kernel"
    stored_node = _emit_native_node_logical(
        prefix=prefix, common=common, name="cann_keypool_cache_write", deps=deps,
        shape=(rows + capacity, width), family="cache_store", dtype=quant.index_dtype, ports=cache_ports,
        execution=replace(
            common_exec,
            lowering=replace(common_exec.lowering, native_kind=Slot.of(SymbolName(symbol)), native_implementation=Slot.of(NativeCallDeclaration(abi_id=Slot.of(symbol), native_kinds=(symbol,), inputs=cache_ports.tensor_inputs, outputs=(key_cache,)))),
            attention=replace(common_exec.attention, tail_rows=Slot.of(valid_tail_rows), cache_visible=Slot.of(True)),
            memory=OpMemoryContract(physical_row_bytes=Slot.of(float(pooled_row))),
        ),
    )
    nodes.append(stored_node)
    declare_group(
        nodes, key=prefix + ".key_pool", role="key_pool", family="pooled_indexer",
        members=tuple(n.op_id for n in nodes), entries=(nodes[0].op_id,), anchor=stored_node.op_id,
        view={"tokens": count, "valid_tokens": sum(v.q_len for v in views),
              "width": width, "pool_size": pool, "completed_pools": completed,
              "pooled_capacity": capacity, "tail_capacity": tail_capacity,
              "cache_dtype": quant.index_dtype, "state_dtype": "fp32"},
        implementation={"native_kind": "KeyPool", "conditions": {
            "caller": IMPLEMENTATION,
            "native_core_schedule": "aic_projection_then_aiv_token_serial_ring"}},
        source=_source_record(), coverage={"kind": "native_caller_declared_wave_program"},
    )
    return tuple(nodes), stored_node.op_id, work, ledger, tail_capacity, capacity, valid_tail_rows


def _emit_row_shard_gather_logical(
    *, prefix: str, common: _BuilderContext, compute_dtype: str, packed: str,
    sizes: tuple[int, ...], divisor: int, forced: bool, valid_rows: int, output_width: int,
    selection_ids: tuple[str, ...], selection_rows: tuple[int, ...],
) -> tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode]:
    row_bytes = output_width * INT32_BYTES
    packet, assembled = max(sizes) * row_bytes, sum(sizes) * row_bytes
    scratch = _emit_native_node_logical(
        prefix=prefix, common=common, name="index_exchange_stage", deps=(packed,),
        shape=(max(sizes), output_width), family="copy", dtype=compute_dtype,
    )
    axis: MeshAxisName = "local_tp" if forced else "tp"
    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName(axis)), steps=Slot.of(divisor - 1),
        local_tp_width=Slot.of(divisor), row_shard_tp=Slot.of(divisor), rank_owned_rows=Slot.of(valid_rows),
        shard_sizes=tuple(RankShardSize(rank, rows) for rank, rows in enumerate(sizes)),
        peer_shard_bytes=tuple(packet for _ in range(divisor - 1)), assembled_bytes=Slot.of(float(assembled)),
        assembled_shape=Slot.of((sum(sizes), output_width)), padded_exchange_bytes=Slot.of(float(packet * divisor)),
        gather_position=Slot.of("before_sfa_consumes_index_topk"),
    )
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=common["layer"], role=_logical_role(common["phase"]), stage=common["stage"], requests=common["requests"])
    ssa.collective(ssa.input("x", (max(sizes), output_width), DTypeCode.INT32, producer=NodeId(scratch.op_id)), kind="allgather", axis=axis, group_size=divisor, dim=0, name="index_kpool_row_shard_gather")
    (wire,) = ssa.emit_logical_nodes()
    wire = replace(wire, sharding=replace(sharding, comm_axis=wire.sharding.comm_axis, collective=wire.sharding.collective, comm_group_size=wire.sharding.comm_group_size))
    gathered = _emit_native_node_logical(
        prefix=prefix, common=common, name="index_exchange_restore", deps=(wire.op_id,),
        shape=(sum(sizes), output_width), family="copy", dtype="int32",
        execution=OpExecutionContract(token_work=OpTokenWorkContract(
            selected_request_ids=selection_ids,
            selected_tokens_by_request=tuple(RequestTokenCount(request, rows) for request, rows in zip(selection_ids, selection_rows, strict=True)),
            selected_token_rows=Slot.of(float(sum(selection_rows))),
        )),
    )
    return scratch, wire, gathered


def _is_pcp_gather_node(node: LogicalOpNode) -> bool:
    pcp = Slot.of(AxisName("pcp"))
    return node.semantic_kind == "allgather" and (
        node.sharding.group_axis == pcp or node.sharding.comm_axis == pcp or node.logical_attrs.group_axis == pcp
    )


def _is_keypool_state_gather_node(node: LogicalOpNode) -> bool:
    return (
        node.semantic_kind == "copy"
        and node.execution.kernels.present
        and node.execution.kernels.value.state_shape.present
    )


def _restore_producer_order_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, prepared: str, query: str, weights: str,
) -> tuple[LogicalOpNode, ...]:
    """Keep KeyPool producer nodes (and PCP index gather) before ``prepared`` in pure SSA."""
    group = prefix + ".key_pool"
    producer_nodes = [
        node for node in nodes
        if any(m.key == group for m in node.execution.lowering.structure_subgraph_memberships)
    ]
    producer_ids = {node.op_id for node in producer_nodes}
    pcp_gathers = [
        node for node in nodes
        if node.op_id not in producer_ids and _is_pcp_gather_node(node)
        and any(dep in producer_ids for dep in node.data_deps)
    ]
    moved_ids = producer_ids | {node.op_id for node in pcp_gathers}
    remaining = [node for node in nodes if node.op_id not in moved_ids]
    rewired = [
        replace(node, data_deps=tuple({dep: None for dep in (*node.data_deps, query, weights)}))
        if _is_keypool_state_gather_node(node) else node
        for node in producer_nodes
    ]
    insert_at = next((idx for idx, node in enumerate(remaining) if node.op_id == prepared), len(remaining))
    return tuple(remaining[:insert_at] + rewired + pcp_gathers + remaining[insert_at:])


def _selection_logical(
    *, prefix: str, common: _BuilderContext, model: ModelSpec, builder_quant: QuantSpec,
    query: str, weights: str, cache: str, views: Sequence[RequestView], plan: LayerPlan,
    quant: QuantSpec, padded_tokens: int, score_mode: str = "linear_weighted_query",
    hierarchy: MemoryHierarchySpec | None = None, runtime: Software | None = None,
    shard_sizes: tuple[int, ...] | None = None, physical_rank: int | None = None,
    parallel: ParallelSpec | None = None, machine: Hardware | None = None,
    options: Mapping[str, JsonValue] | None = None,
) -> tuple[
    tuple[LogicalOpNode, ...], str, Work, float | None, float,
    tuple[int, ...], int, int, int, int, int, int, int, int, int, int,
]:
    """Emit pure SSA native KeyPool selection ``LogicalOpNode``s."""
    opts: Mapping[str, JsonValue] = options if options is not None else {}
    _contract_from(model, builder_quant, views, plan)
    if score_mode not in {"linear_weighted_query", "per_head_relu"}:
        raise ModelingError("native_keypool_reference_score_mode_unknown")
    tokens, heads, width, pool = padded_tokens, plan.index_heads, plan.index_dim, plan.index_kpool
    pool_topk = plan.index_topk // pool
    row_shard = _explicit_width(opts, runtime)
    forced = row_shard is not None
    if not forced:
        plan = replace(plan, index_kpool_always_select_tail=True)
    output_width = plan.index_topk + (pool - 1 if plan.index_kpool_always_select_tail else 0)
    output_columns: JsonValue = output_width
    if "output_buffer_columns" in opts:
        output_columns = opts["output_buffer_columns"]
    if type(output_columns) is not int or output_columns < output_width:
        raise ModelingError("native_keypool_output_buffer_too_narrow")
    live_context = max((v.context + v.q_len for v in views), default=0)
    if "block_table_columns" in opts:
        table_columns = opts["block_table_columns"]
        if isinstance(table_columns, bool) or not isinstance(table_columns, int) or table_columns < 1:
            raise TypeError("native_keypool_block_table_columns_require_int")
        columns = table_columns
    else:
        max_len = runtime.max_model_len if runtime is not None else DEFAULT_MAX_MODEL_LEN
        columns = max(math.ceil(max_len / BLOCK_TABLE_ROW), math.ceil(live_context / BLOCK_TABLE_ROW))
    pool_row_bytes = _pooled_row_bytes(quant, width)
    sizes = shard_sizes or _row_shard(tuple(views), plan, options=opts, runtime=runtime)
    divisor = len(sizes)
    eff_parallel = parallel if parallel is not None else (runtime.parallel if runtime is not None else None)
    rank = resolve_row_shard_rank(opts, divisor, physical_rank=physical_rank, parallel=eff_parallel, machine=machine)
    valid_views = tuple(v for v in views if not v.padding)
    begin = sum(sizes[:rank])
    owned_views = row_slice(valid_views, begin, begin + sizes[rank])
    valid_rows = sizes[rank]
    local_tokens = valid_rows if divisor > 1 else tokens
    native_rows = local_tokens + 1
    return_value = bool(opts["return_value"]) if "return_value" in opts else False
    geometry, work_ledger = _pool_ledger(
        owned_views, plan, quant, native_rows, output_width, pool_row_bytes,
        runtime=runtime, hierarchy=hierarchy, machine=machine, return_value=return_value,
    )
    score_dtype = work_ledger["score_dtype"]
    wave_cache: Sequence[float] = ()
    if "wave_cache_bytes_by_wave" in work_ledger and work_ledger["wave_cache_bytes_by_wave"] is not None:
        wave_cache = work_ledger["wave_cache_bytes_by_wave"]
    compulsory_hbm = 0.0
    if "compulsory_pool_hbm_bytes" in work_ledger:
        compulsory_hbm = work_ledger["compulsory_pool_hbm_bytes"]
    global_geometry = tuple(_selection_for(request, plan) for request in valid_views)
    selection_ids = tuple(v.request_id for v in valid_views)
    selection_rows = tuple(g.selected_tokens for g in global_geometry)
    selected = sum(g.selected_pools for g in geometry)
    pool_work = PoolIndexerParams(
        native_rows, work_ledger["wave_rows"], work_ledger["scanned_pools_by_wave"],
        work_ledger["sparse_count"], work_ledger["sort_selected"], work_ledger["index_output_width"], return_value,
    )
    common_exec = OpExecutionContract(
        attention=OpAttentionContract(
            compress_ratio=Slot.of(pool), query_rows=Slot.of(valid_rows), physical_query_rows=Slot.of(native_rows),
            block_table_columns=Slot.of(columns), sel_topk=Slot.of(plan.index_topk),
            sequences=tuple(SequenceLengthPair(v.q_len, v.context) for v in owned_views),
        ),
        lowering=OpLoweringContract(implementation=Slot.of(IMPLEMENTATION), native_source=Slot.of(_NATIVE_SOURCE)),
        memory=OpMemoryContract(physical_row_bytes=Slot.of(float(pool_row_bytes))),
        token_work=OpTokenWorkContract(
            selected_token_rows=Slot.of(float(sum(g.selected_tokens for g in geometry))),
            selected_request_ids=tuple(v.request_id for v in owned_views),
            selected_tokens_by_request=tuple(
                RequestTokenCount(view.request_id, item.selected_tokens)
                for view, item in zip(owned_views, geometry, strict=True)
            ),
        ),
        kernels=Slot.of(KernelExecutionDeclarations(
            native_requests=Slot.of(len(owned_views) + 1), active_sequences=Slot.of(len(owned_views)),
            score_dtype=Slot.of(op_enums.parse_numeric_format(score_dtype)),
            indexer_kind=Slot.of(op_enums.parse_index_kind(score_mode)),
        )),
    )
    prep_shape = (native_rows, heads, width)
    prep_inputs, prep_outputs, prep_semantics, prep_call = build_nonempty_inputs_contract(
        query=query, prep_shape=prep_shape, req_shape=(len(owned_views) + 1,), source=_NATIVE_SOURCE,
    )
    prepared_node = _emit_native_node_logical(
        prefix=prefix, common=common, name="cann_keypool_nonempty_inputs", deps=(query, weights, cache),
        shape=prep_shape, family="copy", dtype="bf16",
        ports=OpPortContract(tensor_inputs=prep_inputs, tensor_outputs=prep_outputs),
        execution=replace(common_exec, lowering=replace(
            common_exec.lowering, native_kind=Slot.of(SymbolName(_PREPARE_NONEMPTY_SYMBOL)), native_call=Slot.of(prep_call),
        )),
        semantics=Slot.of(prep_semantics),
    )
    work: Work = pool_key_indexer_work(work_ledger)
    scorer = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=len(owned_views) + 1, query_tokens=native_rows,
        scanned_rows=max((item.scanned_pools for item in geometry), default=0),
        index_heads=heads, index_dim=width, topk_items=plan.index_topk, fused_topk=True,
        compress_ratio=pool, query_dtype=parse_dtype_code(score_dtype), cache_dtype=parse_dtype_code(quant.index_dtype),
        return_values=return_value, pool_indexer=Slot.of(pool_work),
    )
    indexer_out = TensorGeometry(PortName("output"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((native_rows, pool_work.index_columns)))
    indexer_extra = (TensorGeometry(PortName("sparse_values"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of((native_rows, pool_topk))),) if return_value else ()
    indexer_call = NativeCallDeclaration(
        abi_id=Slot.of(_POOL_KEY_INDEXER_SYMBOL), caller=Slot.of(_POOL_KEY_INDEXER_SYMBOL), source=Slot.of(_NATIVE_SOURCE),
        inputs=(
            TensorGeometry(PortName("query"), Slot.of(DTypeCode(score_dtype)), Slot.of((native_rows, heads, width)), producer=Slot.of(NodeId(prepared_node.op_id))),
            TensorGeometry(PortName("key"), Slot.of(DTypeCode(quant.index_dtype)), Slot.of((native_rows, width)), producer=Slot.of(NodeId(cache))),
            TensorGeometry(PortName("weights"), Slot.of(DTypeCode.BF16), Slot.of((native_rows, heads))),
        ),
        outputs=(indexer_out, *indexer_extra), native_kinds=(_POOL_KEY_INDEXER_SYMBOL,),
    )
    indices_node = _planned_logical(
        prefix=prefix, common=common, name=POOL_KEY_RECIPE, deps=(prepared_node.op_id, cache),
        shape=(native_rows, heads, width), work=work, kernel=_POOL_KEY_INDEXER_SYMBOL, family="indexer", dtype=score_dtype,
        execution=replace(
            common_exec, lowering=replace(common_exec.lowering, native_call=Slot.of(indexer_call)),
            kernels=Slot.of(replace(common_exec.kernels.value, sparse_indexer=Slot.of(scorer))),
        ),
        output=indexer_out, extra_outputs=indexer_extra,
        semantics=Slot.of(_indexer_semantics(plan=plan, quant=quant, heads=heads, width=width, topk=plan.index_topk)),
    )
    prefix_external: float | None = None
    if hierarchy is not None and runtime is not None:
        indices_node, prefix_external = _apply_pool_prefix_reads_logical(
            indices_node, views=owned_views, plan=plan, pool_row_bytes=pool_row_bytes,
            runtime=runtime, hierarchy=hierarchy, kv_hbm_bytes=compulsory_hbm, kv_mte2_bytes=sum(wave_cache),
        )
    pack_out_shape = (local_tokens, output_width)
    pack_inputs, pack_outputs, pack_semantics, pack_call = build_pack_indices_contract(
        indices=indices_node.op_id, native_rows=native_rows, index_columns=pool_work.index_columns,
        local_tokens=local_tokens, output_width=output_width, source=_NATIVE_SOURCE,
    )
    packed_node = _emit_native_node_logical(
        prefix=prefix, common=common, name="index_topk", deps=(indices_node.op_id,),
        shape=pack_out_shape, family="elementwise", dtype="int32",
        ports=OpPortContract(tensor_inputs=pack_inputs, tensor_outputs=pack_outputs),
        execution=replace(
            common_exec,
            lowering=replace(common_exec.lowering, native_kind=Slot.of(SymbolName("cann_keypool_pack")),
                             kernel=Slot.of(SymbolName("cann_keypool_pack")), native_call=Slot.of(pack_call)),
            attention=replace(common_exec.attention, tail_rows=Slot.of(sum(g.causal_tail_tokens for g in geometry))),
            operands=Slot.of(OperandExecutionDeclaration(selection_capacity=Slot.of(output_width))),
        ),
        semantics=Slot.of(pack_semantics),
    )
    nodes: list[LogicalOpNode] = [prepared_node, indices_node, packed_node]
    anchor = packed_node.op_id
    if divisor > 1:
        scratch, wire, gathered = _emit_row_shard_gather_logical(
            prefix=prefix, common=common, compute_dtype=model.compute_dtype, packed=packed_node.op_id,
            sizes=sizes, divisor=divisor, forced=forced, valid_rows=valid_rows, output_width=output_width,
            selection_ids=selection_ids, selection_rows=selection_rows,
        )
        nodes.extend((scratch, wire, gathered))
        anchor = gathered.op_id
    declare_group(
        nodes, key=prefix + ".pool_key_indexer", role="pool_key_indexer", family="pooled_indexer",
        members=tuple(n.op_id for n in nodes), entries=(prepared_node.op_id,), anchor=anchor,
        view={"tokens": local_tokens, "valid_tokens": valid_rows, "native_tokens": native_rows,
              "global_tokens": padded_tokens, "heads": heads, "width": width,
              "pool_size": pool, "pool_topk": pool_topk, "output_width": output_width,
              "query_dtype": "bf16", "cache_dtype": quant.index_dtype, "score_mode": score_mode,
              "score_dtype": quant.index_dtype, "pool_row_bytes": pool_row_bytes, "row_shard_tp": divisor},
        implementation={"native_kind": "PoolKeyIndexer", "conditions": {
            "caller": IMPLEMENTATION,
            "native_core_schedule": "32_aic_wave_quant_mode_0_score_topk_expand",
            "row_shard": ("ascend_indexer_kpool_row_shard" if divisor > 1 else "replicated_query_plane")}},
        source=_source_record(), coverage={"kind": "native_caller_declared_wave_program"},
    )
    return (
        tuple(nodes), anchor, work, prefix_external, compulsory_hbm,
        sizes, divisor, valid_rows, local_tokens, native_rows, len(owned_views),
        columns, selected, output_width, output_columns, pool_row_bytes,
    )


producer_logical = _producer_logical
restore_producer_order_logical = _restore_producer_order_logical
selection_logical = _selection_logical
