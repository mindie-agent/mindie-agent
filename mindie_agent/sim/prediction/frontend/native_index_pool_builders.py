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
from mindie_agent.sim.catalog.config import replace_declarations, sorted_declarations
from mindie_agent.sim.catalog.index_pool import pool_selection
from mindie_agent.sim.catalog.ops import compute_dtype_for
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, DTypeFlops, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import PoolIndexerParams, SparseIndexerKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalRole
from mindie_agent.sim.ir.op_contracts import (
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
    RoundingMode,
    SaturationMode,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.prediction.frontend.index_pool_builders import _selection_for, row_slice
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import index_layer_norm
from mindie_agent.sim.prediction.frontend.native_index_pool_geometry import (
    FP8_INDEX_DTYPES,
    FP32_BYTES,
    INT32_BYTES,
    _apply_pool_prefix_reads,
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
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import project_json

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.index_pool import PoolSelection
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.prediction.frontend.native_indexer_work import (
        _KeyPoolLedger,
    )
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec, Work
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.stack import StackValue
    from mindie_agent.sim.schema.workload import RequestView

_CALLER_ASCEND_CALLER_UPSTREAM = SourceRef('vllm-project/vllm-ascend', '', '', '')


_CALLER_ATTENTION_INDEXER_KPOOL_PY = SourceRef('', '', 'vllm_ascend/attention/indexer_kpool.py', '')


POSITION_AND_GATE_BYTES = 8


SLOT_AND_POSITION_BYTES = 8


IMPLEMENTATION = "ascend_cann_keypool_caller"


FP8_BYTES = int(dtype_bytes("fp8_e4m3"))


INT8_BYTES = int(dtype_bytes("int8"))


FP16_BYTES = int(dtype_bytes("fp16"))


INT64_BYTES = int(dtype_bytes("int64"))


INDEX_POOL_SCALES = 1


SUPPORTED_INDEX_DTYPES = frozenset({"bf16", "int8", *FP8_INDEX_DTYPES})


SUPPORTED_INDEX_SCALES = frozenset({"fp32", "fp16"})


POOL_PROJECTION_CATEGORIES = ("indexer.pool_projection", "indexer.pool_gate")


SUPPORTED_HEAD_WEIGHTS = frozenset({("bf16", "bf16"), ("fp32", "fp32")})


SUPPORTED_PHASES = frozenset({"prefill", "decode", "draft"})


POOL_KEY_RECIPE = "cann_pool_key_indexer"


KEY_POOL_RECIPE = "cann_key_pool"


ROW_SHARD_GATHER = "ring_allgather"


BLOCK_TABLE_ROW = 128


REQUEST_METADATA_BYTES = 24


POOL_PROJECTION_FLOPS = 4


COPY_TILE_ELEMENTS = 8192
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


class _KeyPoolBuilder(Protocol):
    model: ModelSpec
    prefix: str
    common: _BuilderContext
    ops: list[OpSpec]

    @property
    def quant(self) -> QuantSpec: ...

    def add(self, op: OpSpec) -> str: ...

    def work(
        self, name: str, deps: Sequence[str], shape: tuple[int, ...], *,
        flops: float = 0, vector: float = 0, read: float = 0, write: float = 0,
        family: str = "attention", dtype: str | None = None, recipe: str | None = None,
        execution: OpExecutionContract = ..., ports: OpPortContract = ...,
    ) -> str: ...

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
    columns = options.get("block_table_columns",
                          math.ceil(runtime.max_model_len / BLOCK_TABLE_ROW))
    if (not isinstance(capacity, int) or capacity < max(pools)
            or not isinstance(columns, int) or columns < 1):
        raise ModelingError("native_keypool_requires_positive_table_and_tail_capacity_at_least_pool")
    row_shard = _explicit_width(options, runtime)
    caller: dict[str, JsonValue] = {
        "implementation": IMPLEMENTATION, "tail_capacity": capacity,
        "block_table_columns": columns,
        "block_table_columns_explicit": "block_table_columns" in options,
        "row_shard_tp": project_json(row_shard) if row_shard is not None else JsonNull.NULL,
        "source": _source_record(),
    }
    updated = replace_declarations(model.metadata, {"native_keypool_caller": caller})
    # The analytic prefill fallback executes the checkpoint's BF16 wk/wgate
    # projections.  Bind those two categories to the resident native format so
    # prefill and the native decode caller read the same checkpoint weights;
    # an explicit caller override (including a parent role) still wins.
    native_format = model.quant.value.native_format
    dtype_bytes(native_format)
    explicit = dict(model.quant.value.category_overrides)

    def declared(category: str) -> bool:
        names = category.split(".")
        return any(".".join(names[:index + 1]) in explicit
                   for index in range(len(names)))

    additions = tuple(
        (category, (("weight_format", native_format),
                    ("activation_format", native_format)))
        for category in POOL_PROJECTION_CATEGORIES
        if not declared(category))
    quant = (replace(model.quant.value, category_overrides=(
        *model.quant.value.category_overrides, *additions))
        if additions else model.quant.value)
    return declare_keypool_mtp_cache(replace(model, quant=Slot.of(quant), metadata=sorted_declarations(updated)))


def _supported(views: Sequence[RequestView], plan: LayerPlan, model: ModelSpec, quant: QuantSpec) -> bool:
    """Native causal TND scorer with BF16 projections and the declared cache dtype."""
    from mindie_agent.sim.catalog.quant import projection_quant
    # The builder's per-layer prepared quant is the operand contract; a
    # caller-supplied model-level preset may still be W8A8.
    resolved = projection_quant(quant, plan)
    weights = compute_dtype_for(resolved, "indexer.weights")
    return bool(
        plan.index_kpool_compress and plan.index_kpool > 1
        and plan.index_input == "hidden" and not plan.compress_ratio
        and not plan.qk_rope_head_dim
        and model.activation_dtype == "bf16"
        and resolved.index_dtype in SUPPORTED_INDEX_DTYPES
        and (resolved.index_dtype not in FP8_INDEX_DTYPES | {"int8"}
             or resolved.index_scale_dtype in SUPPORTED_INDEX_SCALES)
        and all(v.phase in SUPPORTED_PHASES and v.q_len >= 1 for v in views)
        and weights in SUPPORTED_HEAD_WEIGHTS)


def supported(*, views: Sequence[RequestView], plan: LayerPlan, model: ModelSpec, quant: QuantSpec) -> bool:
    """Public preflight for the native caller's declared call domain."""
    return _supported(views, plan, model, quant)


def _contract(
    b: _KeyPoolBuilder, views: Sequence[RequestView], plan: LayerPlan, quant: QuantSpec,
) -> Mapping[str, JsonValue]:
    if not _supported(views, plan, b.model, b.quant):
        raise ModelingError("native_keypool_caller_requires_bf16_nope_decode_and_declared_head_weights")
    entry = declared_field(b.model.metadata, "native_keypool_caller")
    if not entry.present:
        raise KeyError("native_keypool_caller")
    declaration = entry.value
    if not isinstance(declaration, dict):
        raise TypeError("native_keypool_caller_requires_mapping")
    return declaration


def _pooled_scale_bytes(quant: QuantSpec) -> int:
    """Declared scale bytes of one quantized pool row (FP32 for FP8, FP16 for INT8, or none)."""
    if quant.index_dtype not in FP8_INDEX_DTYPES | {"int8"}:
        return 0
    if str(quant.index_scale_dtype) in {"", "none"}:
        return 0
    scale_bytes = FP16_BYTES if str(quant.index_scale_dtype) == "fp16" else FP32_BYTES
    return INDEX_POOL_SCALES * scale_bytes


def _pooled_row_bytes(quant: QuantSpec, width: int) -> int:
    """One quantized pool row: payload plus its declared group scale."""
    if quant.index_dtype in FP8_INDEX_DTYPES:
        return width * FP8_BYTES + _pooled_scale_bytes(quant)
    if quant.index_dtype == "int8":
        return width * INT8_BYTES + _pooled_scale_bytes(quant)
    return width * int(dtype_bytes(quant.index_dtype))


def _planned(
    b: _KeyPoolBuilder, name: str, deps: Sequence[str], shape: tuple[int, ...], work: Work,
    *, kernel: str, family: str, dtype: str, execution: OpExecutionContract, output: TensorGeometry,
    extra_outputs: tuple[TensorGeometry, ...] = (),
    input_bindings: Slot[tuple[PortBindingRecord, ...]] = EMPTY_SLOT,
) -> str:
    """Bind one native occurrence to exactly the work its program consumes."""
    symbol = SymbolName(kernel)
    resources = work.resources
    work_terms = ResourceWorkTerms(
        aiv_ops=resources.get("vector", 0.0), mte1_bytes=resources.get("mte1", 0.0),
        mte2_aic_bytes=resources.get("mte2", 0.0), mte3_bytes=resources.get("mte3", 0.0),
        fixpipe_bytes=resources.get("fixpipe", 0.0), l2_bytes=resources.get("l2", 0.0),
    )
    op_id = b.work(
        name, deps, shape, family=family, dtype=dtype,
        ports=OpPortContract(
            input_bindings=input_bindings,
            tensor_outputs=(output, *extra_outputs),
        ),
        execution=replace(execution, lowering=replace(
            execution.lowering, kernel=Slot.of(symbol), native_kind=Slot.of(symbol), resource_work=Slot.of(work_terms),
        )),
    )
    b.ops[-1] = replace(
        b.ops[-1], source_boundary="kernel", hbm_bytes=resources.get("hbm", 0.0),
        mte2_bytes=resources.get("mte2", 0.0), mte3_bytes=resources.get("mte3", 0.0),
        vector_ops=resources.get("vector", 0.0), link_bytes=resources.get("link", 0.0),
        flops=sum(work.matrix.values()),
        matrix_flops_typed=tuple(DTypeFlops(DTypeCode(code), flops) for code, flops in sorted(work.matrix.items())
                                 if flops),
    )
    return op_id


def _keypool_ledger(
    views: Sequence[RequestView], plan: LayerPlan, model: ModelSpec, count: int,
) -> tuple[tuple[PoolSelection, ...], _KeyPoolLedger]:
    live_views = tuple(v for v in views if not v.padding and int(v.q_len) > 0)
    geometry = tuple(pool_selection(
        v.q_len, v.context, plan.index_topk, plan.index_kpool,
        always_select_tail=plan.index_kpool_always_select_tail) for v in live_views)
    query_lengths = tuple(int(v.q_len) for v in live_views)
    contexts = tuple(int(v.context) for v in live_views)
    completed_by_request = tuple(int(g.completed_pools) for g in geometry)
    completed = sum(completed_by_request)
    width = plan.index_dim
    act_bytes = dtype_bytes(model.activation_dtype)
    return geometry, {
        "batch": len(live_views),
        "steps": max(query_lengths, default=0),
        "query_lengths": query_lengths,
        "contexts_by_request": contexts,
        "completed_pools_by_request": completed_by_request,
        "pool_size": plan.index_kpool,
        "width": width,
        "completed_pools": completed,
        "projection_flops": (float(POOL_PROJECTION_FLOPS) * count * width
                             * model.hidden_size),
        "hidden_bytes": float(count) * model.hidden_size * act_bytes,
        "weight_bytes": 2.0 * width * model.hidden_size * act_bytes,
        # KeyPoolBlockCube::CopyOutMm1Res writes FP32 key & gate workspaces via Fixpipe.
        "projection_output_bytes": 2.0 * float(count) * width * FP32_BYTES,
    }


def producer(
    b: _KeyPoolBuilder, *, source: str, views: Sequence[RequestView], plan: LayerPlan,
    model: ModelSpec, quant: QuantSpec, padded_tokens: int, **options: JsonValue,
) -> tuple[str, None]:
    declaration = _contract(b, views, plan, quant)
    count, width, pool, batch = padded_tokens, plan.index_dim, plan.index_kpool, len(views)
    _, ledger = _keypool_ledger(views, plan, model, count)
    tail_capacity = declaration["tail_capacity"]
    if not isinstance(tail_capacity, int):
        raise TypeError("native_keypool_tail_capacity_requires_int")
    completed = ledger["completed_pools"]
    capacity = min(count, count // pool + batch)
    state_bytes = batch * pool * 2 * width * FP32_ELEMENT_BYTES
    valid_views = tuple(v for v in views if not v.padding and int(v.q_len) > 0)
    common = OpExecutionContract(
        attention=OpAttentionContract(
            compress_ratio=Slot.of(pool), query_rows=Slot.of(sum(v.q_len for v in valid_views)),
            physical_query_rows=Slot.of(count),
            sequences=tuple(SequenceLengthPair(v.q_len, v.context) for v in valid_views),
        ),
        lowering=OpLoweringContract(implementation=Slot.of(IMPLEMENTATION), native_source=Slot.of(_NATIVE_SOURCE)),
        token_work=OpTokenWorkContract(payload_rows=Slot.of(completed)),
    )
    start = len(b.ops)
    gather_shape = (batch, pool, _POOL_STATE_COPIES * width)
    state_shape = (1 + _POOL_STATE_COPIES * batch, pool, _POOL_STATE_COPIES * width)
    gather_ports = OpPortContract(
        tensor_inputs=(
            TensorGeometry(PortName("self"), Slot.of(DTypeCode.FP32), Slot.of(state_shape)),
            TensorGeometry(PortName("index"), Slot.of(DTypeCode.INT64), Slot.of(gather_shape)),
        ),
        tensor_outputs=(
            TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of(gather_shape)),
        ),
    )
    gather_semantics = VectorSemantics(
        inputs=(
            (PortName("self"), _vector_port("self", "fp32", state_shape)),
            (PortName("index"), _vector_port("index", "int64", gather_shape)),
        ),
        terms=(VectorTermBinding(
            "out", "indexed_move", "gather", ("self", "index"),
            gather_shape, DTypeCode.FP32,
        ),),
        outputs=((PortName("out"), _vector_port("out", "fp32", gather_shape)),),
        independent_rows=0,
    )
    gather = b.work(
        "cann_keypool_state_gather", (source,), gather_shape,
        read=state_bytes + batch * pool * POSITION_AND_GATE_BYTES, write=state_bytes, family="copy", dtype="fp32",
        ports=gather_ports,
        execution=replace(common, kernels=Slot.of(KernelExecutionDeclarations(
            state_shape=Slot.of(state_shape),
            workspace_bytes=Slot.of(float((1 + _POOL_STATE_COPIES * batch) * pool * _POOL_STATE_COPIES * width * FP32_ELEMENT_BYTES)),
        ))),
    )
    b.ops[-1] = b.ops[-1].with_semantics(gather_semantics)
    work: Work = key_pool_work(ledger)
    keypool_out = TensorGeometry(PortName("output"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((capacity, width)))
    keypool_call = NativeCallDeclaration(
        abi_id=Slot.of(_KEY_POOL_SYMBOL),
        caller=Slot.of(_KEY_POOL_SYMBOL),
        source=Slot.of(_NATIVE_SOURCE),
        inputs=(
            TensorGeometry(PortName("hidden"), Slot.of(DTypeCode.BF16), Slot.of((count, model.hidden_size)),
                           producer=Slot.of(NodeId(source))),
            TensorGeometry(PortName("state"), Slot.of(DTypeCode.FP32), Slot.of(gather_shape),
                           producer=Slot.of(NodeId(gather))),
        ),
        outputs=(keypool_out,),
        native_kinds=(_KEY_POOL_SYMBOL,),
    )
    pooled = _planned(
        b, KEY_POOL_RECIPE, (source, gather), (count, width, model.hidden_size),
        work, kernel=_KEY_POOL_SYMBOL, family="key_pool", dtype="bf16",
        execution=replace(common, lowering=replace(common.lowering, native_call=Slot.of(keypool_call))),
        # The sequence-parallel trim is a zero-copy barrier with a BF16 output.
        input_bindings=Slot.of((PortBindingRecord(NodeId(source), PortName("output")),)),
        output=keypool_out,
    )
    b.ops[-1] = b.ops[-1].with_semantics(_indexer_semantics(
        plan=plan, quant=quant, heads=plan.index_heads, width=width, topk=plan.index_topk,
    ))
    deps: tuple[str, ...] = (pooled,)
    if tail_capacity > pool:
        retained_width = min(tail_capacity, max(v.q_len for v in views))
        rows = batch * retained_width
        gathered = b.work("cann_keypool_retained_hidden", (pooled, source), (rows, model.hidden_size),
            read=rows * (model.hidden_size * 2 + SLOT_AND_POSITION_BYTES), write=rows * model.hidden_size * 2,
            family="copy", dtype="bf16", execution=common)
        outputs = []
        for name in ("key", "gate"):
            projected = b.work("cann_keypool_rollback_" + name, (gathered,), (rows, width, model.hidden_size),
                flops=2 * rows * width * model.hidden_size,
                read=(rows * model.hidden_size + width * model.hidden_size) * 2,
                write=rows * width * 2, family="gemm", dtype="bf16", execution=common,
                ports=OpPortContract(tensor_outputs=(
                    TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((rows, width))),
                )))
            if name == "key":
                # ``aclnnLayerNorm`` legalizes BF16->FP32 input via affine contract
                # and outputs FP32 directly into ``_write_keypool_caches_kernel``.
                normalized: str = index_layer_norm(
                    b, source=projected, rows=rows, width=width, native=False, explicit_fp32_wrapper=True)
                outputs.append(normalized)
            else:
                cast_name = "cann_keypool_rollback_" + name + "_fp32"
                ssa = LogicalGraphBuilder(
                    prefix=b.prefix, layer_idx=b.common["layer"],
                    role=_logical_role(b.common["phase"]),
                    stage=b.common["stage"], requests=b.common["requests"],
                )
                gate_in = ssa.input("x", (rows, width), DTypeCode.BF16, producer=NodeId(projected))
                cast_term = VectorTermBinding(
                    "out", "cast", "convert", ("x",), (rows, width), DTypeCode.BF16,
                    conversion=Slot.of(CastConversionSpec(
                        DTypeCode.BF16, DTypeCode.FP32,
                        RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW,
                    )),
                )
                ssa.vector_ssa(
                    (cast_term,), ((PortName("x"), gate_in),),
                    name=cast_name, recipe=cast_name, family=OpFamilyId("cast"),
                )
                cast_op, = ssa.emit_op_spec_bridge()
                outputs.append(b.add(replace(cast_op, execution=common)))
        tail_key = outputs[0]
        tail_gate = outputs[1]
        deps = (pooled, tail_key, tail_gate) if tail_key else (pooled,)
        valid_tail_rows = sum(min(v.q_len, retained_width) for v in views)
    else:
        rows = batch * pool
        valid_tail_rows = sum((v.context + v.q_len) % pool for v in views)
    pooled_row = _pooled_row_bytes(quant, width)
    tail_row_bytes = 2 * width * FP32_BYTES
    # The caller publishes the quantized pooled rows and the BF16 key-cache plane.
    pooled_cache = TensorGeometry(PortName("pooled_cache"), Slot.of(DTypeCode(quant.index_dtype)),
                                  Slot.of((capacity, width)))
    key_cache = TensorGeometry(PortName("key_cache"), Slot.of(DTypeCode.BF16), Slot.of((rows, width)))
    ports = OpPortContract(
        tensor_inputs=(
            TensorGeometry(PortName("keys"), Slot.of(DTypeCode.BF16), Slot.of((capacity, width)),
                           producer=Slot.of(NodeId(pooled)), producer_port=Slot.of(PortName("output"))),
            TensorGeometry(PortName("slots"), Slot.of(DTypeCode.INT32), Slot.of((capacity,))),
        ),
        tensor_outputs=(pooled_cache, key_cache),
    )
    symbol = "_write_keypool_caches_kernel"
    stored = b.work("cann_keypool_cache_write", deps, (rows + capacity, width),
        read=valid_tail_rows * tail_row_bytes + completed * width * 2
             + (rows + capacity) * INT64_BYTES,
        write=valid_tail_rows * tail_row_bytes + completed * pooled_row,
        family="cache_store", dtype=quant.index_dtype, ports=ports,
        execution=replace(
            common, lowering=replace(common.lowering, native_kind=Slot.of(SymbolName(symbol)),
                                     native_implementation=Slot.of(NativeCallDeclaration(
                                         abi_id=Slot.of(symbol), native_kinds=(symbol,),
                                         inputs=ports.tensor_inputs, outputs=(key_cache,),
                                     ))),
            attention=replace(common.attention, tail_rows=Slot.of(valid_tail_rows), cache_visible=Slot.of(True)),
            memory=OpMemoryContract(physical_row_bytes=Slot.of(float(pooled_row))),
        ),
    )
    members = tuple(op.op_id for op in b.ops[start:])
    view: dict[str, JsonValue] = {
        "tokens": count, "valid_tokens": sum(v.q_len for v in views), "width": width,
        "pool_size": pool, "completed_pools": completed, "pooled_capacity": capacity,
        "tail_capacity": tail_capacity, "cache_dtype": quant.index_dtype, "state_dtype": "fp32",
    }
    implementation: dict[str, JsonValue] = {"native_kind": "KeyPool", "conditions": {
        "caller": IMPLEMENTATION,
        "native_core_schedule": "aic_projection_then_aiv_token_serial_ring",
    }}
    coverage: dict[str, JsonValue] = {"kind": "native_caller_declared_wave_program"}
    declare_group(b.ops, key=b.prefix + ".key_pool", role="key_pool", family="pooled_indexer",
        members=members, entries=(gather,), anchor=stored, view=view,
        implementation=implementation, source=_source_record(), coverage=coverage)
    return stored, None


def _emit_row_shard_gather(
    b: _KeyPoolBuilder, packed: str, sizes: tuple[int, ...], divisor: int, forced: bool,
    valid_rows: int, output_width: int, selection_ids: tuple[str, ...], selection_rows: tuple[int, ...],
) -> tuple[str, str, str]:
    row_bytes = output_width * INT32_BYTES
    packet = max(sizes) * row_bytes
    assembled = sum(sizes) * row_bytes
    scratch = b.work("index_exchange_stage", (packed,), (max(sizes), output_width),
                     read=valid_rows * row_bytes, write=packet, family="copy")
    axis: MeshAxisName = "local_tp" if forced else "tp"
    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName(axis)), steps=Slot.of(divisor - 1),
        local_tp_width=Slot.of(divisor), row_shard_tp=Slot.of(divisor), rank_owned_rows=Slot.of(valid_rows),
        shard_sizes=tuple(RankShardSize(rank, rows) for rank, rows in enumerate(sizes)),
        peer_shard_bytes=tuple(packet for _ in range(divisor - 1)), assembled_bytes=Slot.of(float(assembled)),
        assembled_shape=Slot.of((sum(sizes), output_width)), padded_exchange_bytes=Slot.of(float(packet * divisor)),
        gather_position=Slot.of("before_sfa_consumes_index_topk"),
    )
    ssa = LogicalGraphBuilder(
        prefix=b.prefix, layer_idx=b.common["layer"],
        role=_logical_role(b.common["phase"]),
        stage=b.common["stage"], requests=b.common["requests"],
    )
    staged_val = ssa.input("x", (max(sizes), output_width), DTypeCode.INT32, producer=NodeId(scratch))
    ssa.collective(
        staged_val, kind="allgather", axis=axis, group_size=divisor, dim=0,
        name="index_kpool_row_shard_gather", recipe=ROW_SHARD_GATHER,
    )
    wire_op, = ssa.emit_op_spec_bridge()
    wire = b.add(replace(
        wire_op,
        sharding=replace(
            sharding,
            comm_axis=wire_op.sharding.comm_axis,
            collective=wire_op.sharding.collective,
            comm_group_size=wire_op.sharding.comm_group_size,
        ),
    ))
    gathered = b.work(
        "index_exchange_restore", (wire,), (sum(sizes), output_width),
        read=assembled, write=assembled, family="copy", dtype="int32",
        execution=OpExecutionContract(token_work=OpTokenWorkContract(
            selected_request_ids=selection_ids,
            selected_tokens_by_request=tuple(
                RequestTokenCount(request, rows) for request, rows in zip(selection_ids, selection_rows, strict=True)
            ),
            selected_token_rows=Slot.of(float(sum(selection_rows))),
        )),
    )
    return scratch, wire, gathered


def _restore_producer_order(b: _KeyPoolBuilder, prepared: str, query: str, weights: str) -> None:
    """Keep KeyPool producer ops (and PCP index gather) before ``prepared``."""
    group = b.prefix + ".key_pool"
    producer_ops = [op for op in b.ops if any(
        membership.key == group for membership in op.execution.lowering.structure_subgraph_memberships
    )]
    producer_ids = {op.op_id for op in producer_ops}
    pcp_gathers = [
        op for op in b.ops
        if op.op_id not in producer_ids and op.recipe == "pcp_index_gather"
        and any(dep in producer_ids for dep in op.deps)
    ]
    moved_ids = producer_ids | {op.op_id for op in pcp_gathers}
    remaining = [op for op in b.ops if op.op_id not in moved_ids]
    rewired_producers = [
        replace(op, deps=tuple({dep: None for dep in (*op.deps, query, weights)}))
        if op.recipe == "cann_keypool_state_gather" else op
        for op in producer_ops
    ]
    insert_at = next(
        (idx for idx, op in enumerate(remaining) if op.op_id == prepared),
        len(remaining),
    )
    b.ops = remaining[:insert_at] + rewired_producers + pcp_gathers + remaining[insert_at:]


def selection(
    b: _KeyPoolBuilder, *, query: str, weights: str, cache: str,
    views: Sequence[RequestView], plan: LayerPlan, quant: QuantSpec, padded_tokens: int,
    score_mode: str = "linear_weighted_query", hierarchy: MemoryHierarchySpec | None = None,
    runtime: Software | None = None, shard_sizes: tuple[int, ...] | None = None,
    physical_rank: int | None = None, parallel: ParallelSpec | None = None,
    machine: Hardware | None = None, **options: JsonValue,
) -> str:
    declaration = _contract(b, views, plan, quant)
    if score_mode not in {"linear_weighted_query", "per_head_relu"}:
        raise ModelingError("native_keypool_reference_score_mode_unknown")
    tokens, heads, width, pool = padded_tokens, plan.index_heads, plan.index_dim, plan.index_kpool
    pool_topk = plan.index_topk // pool
    row_shard = _explicit_width(options, runtime)
    forced = row_shard is not None
    if not forced:
        plan = replace(plan, index_kpool_always_select_tail=True)
    output_width = plan.index_topk + (pool - 1 if plan.index_kpool_always_select_tail else 0)
    output_columns = options.get("output_buffer_columns", output_width)
    if type(output_columns) is not int or output_columns < output_width:
        raise ModelingError("native_keypool_output_buffer_too_narrow")
    live_context = max((v.context + v.q_len for v in views), default=0)
    table_columns = declaration["block_table_columns"]
    if not isinstance(table_columns, int):
        raise TypeError("native_keypool_block_table_columns_require_int")
    columns = (table_columns if declaration.get("block_table_columns_explicit", True)
               else max(table_columns, math.ceil(live_context / BLOCK_TABLE_ROW)))
    pool_row_bytes = _pooled_row_bytes(quant, width)
    sizes = shard_sizes
    if not sizes:
        computed_sizes: tuple[int, ...] = _row_shard(tuple(views), plan, options=options, runtime=runtime)
        sizes = computed_sizes
    divisor = len(sizes)
    eff_parallel = parallel if parallel is not None else (runtime.parallel if runtime is not None else None)
    rank = resolve_row_shard_rank(
        options, divisor, physical_rank=physical_rank, parallel=eff_parallel, machine=machine,
    )
    valid_views = tuple(v for v in views if not v.padding)
    begin = sum(sizes[:rank])
    owned_views = row_slice(valid_views, begin, begin + sizes[rank])
    valid_rows = sizes[rank]
    local_tokens = valid_rows if divisor > 1 else tokens
    # The captured graph appends one sentinel request, so the native call owns
    # one dummy query row beyond the padded partition.
    native_rows = local_tokens + 1
    return_value = bool(options.get("return_value", False))
    geometry, work_ledger = _pool_ledger(
        owned_views, plan, quant, native_rows, output_width, pool_row_bytes,
        runtime=runtime, hierarchy=hierarchy, machine=machine, return_value=return_value,
    )
    score_dtype = work_ledger["score_dtype"]
    wave_cache = work_ledger.get("wave_cache_bytes_by_wave") or ()
    compulsory_hbm = work_ledger.get("compulsory_pool_hbm_bytes", 0.0)
    # The row-shard gather assembles the complete selection plane, so its
    # declared per-request rows cover every request, not only the local badge.
    global_geometry: list[PoolSelection] = []
    for request in valid_views:
        selected_pool: PoolSelection = _selection_for(request, plan)
        global_geometry.append(selected_pool)
    selection_ids = tuple(v.request_id for v in valid_views)
    selection_rows = tuple(g.selected_tokens for g in global_geometry)
    selected = sum(g.selected_pools for g in geometry)
    pool_work = PoolIndexerParams(
        native_rows, work_ledger["wave_rows"], work_ledger["scanned_pools_by_wave"],
        work_ledger["sparse_count"], work_ledger["sort_selected"], work_ledger["index_output_width"],
        return_value,
    )
    common = OpExecutionContract(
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
            score_dtype=Slot.of(op_enums.parse_numeric_format(score_dtype)), indexer_kind=Slot.of(op_enums.parse_index_kind(score_mode)),
        )),
    )
    input_bytes = (local_tokens * heads * (width + 1) * _POOL_STATE_COPIES
                   + len(owned_views) * (REQUEST_METADATA_BYTES + columns * INT32_BYTES))
    req_shape = (len(owned_views) + 1,)
    prep_shape = (native_rows, heads, width)
    prep_inputs, prep_outputs, prep_semantics, prep_call = build_nonempty_inputs_contract(
        query=query, prep_shape=prep_shape, req_shape=req_shape, source=_NATIVE_SOURCE,
    )
    prepared = b.work(
        "cann_keypool_nonempty_inputs", (query, weights, cache), prep_shape,
        read=input_bytes, write=input_bytes, vector=len(owned_views) + 1, family="copy", dtype="bf16",
        ports=OpPortContract(
            tensor_inputs=prep_inputs, tensor_outputs=prep_outputs,
        ),
        execution=replace(common, lowering=replace(
            common.lowering,
            native_kind=Slot.of(SymbolName(_PREPARE_NONEMPTY_SYMBOL)),
            native_call=Slot.of(prep_call),
        )),
    )
    b.ops[-1] = b.ops[-1].with_semantics(prep_semantics)
    work: Work = pool_key_indexer_work(work_ledger)
    scorer = SparseIndexerKernelSpec(
        variant="lightning_indexer_fused_topk", batch_size=len(owned_views) + 1, query_tokens=native_rows,
        scanned_rows=max((item.scanned_pools for item in geometry), default=0),
        index_heads=heads, index_dim=width, topk_items=plan.index_topk, fused_topk=True,
        compress_ratio=pool, query_dtype=parse_dtype_code(score_dtype), cache_dtype=parse_dtype_code(quant.index_dtype),
        return_values=return_value, pool_indexer=Slot.of(pool_work),
    )
    indexer_out = TensorGeometry(
        PortName("output"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((native_rows, pool_work.index_columns)),
    )
    indexer_extra = (TensorGeometry(
        PortName("sparse_values"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of((native_rows, pool_topk)),
    ),) if return_value else ()
    indexer_call = NativeCallDeclaration(
        abi_id=Slot.of(_POOL_KEY_INDEXER_SYMBOL),
        caller=Slot.of(_POOL_KEY_INDEXER_SYMBOL),
        source=Slot.of(_NATIVE_SOURCE),
        inputs=(
            TensorGeometry(PortName("query"), Slot.of(DTypeCode(score_dtype)), Slot.of((native_rows, heads, width)),
                           producer=Slot.of(NodeId(prepared))),
            TensorGeometry(PortName("key"), Slot.of(DTypeCode(quant.index_dtype)), Slot.of((native_rows, width)),
                           producer=Slot.of(NodeId(cache))),
            TensorGeometry(PortName("weights"), Slot.of(DTypeCode.BF16), Slot.of((native_rows, heads))),
        ),
        outputs=(indexer_out, *indexer_extra),
        native_kinds=(_POOL_KEY_INDEXER_SYMBOL,),
    )
    indices = _planned(
        b, POOL_KEY_RECIPE, (prepared, cache), (native_rows, heads, width), work, kernel=_POOL_KEY_INDEXER_SYMBOL,
        family="indexer", dtype=score_dtype, execution=replace(
            common,
            lowering=replace(common.lowering, native_call=Slot.of(indexer_call)),
            kernels=Slot.of(replace(common.kernels.value, sparse_indexer=Slot.of(scorer))),
        ),
        output=indexer_out,
        extra_outputs=indexer_extra,
    )
    b.ops[-1] = b.ops[-1].with_semantics(_indexer_semantics(
        plan=plan, quant=quant, heads=heads, width=width, topk=plan.index_topk,
    ))
    if hierarchy is not None and runtime is not None:
        by_id = {op.op_id: op for op in b.ops}
        scored = by_id[indices]
        # Compulsory HBM is already the physical pool-interval union; pass
        # compulsory HBM vs wave MTE2 rescans so L2 spill never drives HBM negative.
        kv_hbm = compulsory_hbm
        kv_mte2 = sum(wave_cache)
        updated: OpSpec = _apply_pool_prefix_reads(
            scored, views=owned_views, plan=plan,
            pool_row_bytes=pool_row_bytes, runtime=runtime,
            hierarchy=hierarchy, kv_hbm_bytes=kv_hbm,
            kv_mte2_bytes=kv_mte2)
        b.ops[b.ops.index(scored)] = updated
    # The generic MLA composer creates cache producers first. This caller
    # computes Q/head weights before entering the producer, then gathers state
    # and calls KeyPool. Restore that real enqueue/dependency order while
    # keeping producer ops (and any PCP index gather consuming them) strictly
    # before ``cann_keypool_nonempty_inputs`` so the DAG stays topological.
    _restore_producer_order(b, prepared, query, weights)
    pack_out_shape = (local_tokens, output_width)
    pack_inputs, pack_outputs, pack_semantics, pack_call = build_pack_indices_contract(
        indices=indices, native_rows=native_rows, index_columns=pool_work.index_columns,
        local_tokens=local_tokens, output_width=output_width, source=_NATIVE_SOURCE,
    )
    packed = b.work("index_topk", (indices,), pack_out_shape,
        read=selected * pool * INT32_BYTES + (valid_rows + local_tokens) * INT64_BYTES,
        write=local_tokens * output_columns * INT32_BYTES, vector=local_tokens * output_columns,
        family="elementwise", dtype="int32",
        ports=OpPortContract(
            tensor_inputs=pack_inputs, tensor_outputs=pack_outputs,
        ),
        execution=replace(
            common, lowering=replace(common.lowering, native_kind=Slot.of(SymbolName("cann_keypool_pack")),
                                     kernel=Slot.of(SymbolName("cann_keypool_pack")),
                                     native_call=Slot.of(pack_call)),
            attention=replace(common.attention, tail_rows=Slot.of(sum(g.causal_tail_tokens for g in geometry))),
            operands=Slot.of(OperandExecutionDeclaration(selection_capacity=Slot.of(output_width))),
        ),
    )
    b.ops[-1] = b.ops[-1].with_semantics(pack_semantics)
    gathered = packed
    group_ops: tuple[str, ...] = (prepared, indices, packed)
    if divisor > 1:
        scratch, wire, gathered = _emit_row_shard_gather(
            b, packed, sizes, divisor, forced, valid_rows, output_width,
            selection_ids, selection_rows)
        group_ops += (scratch, wire, gathered)
    # The producer group is re-appended after `start` while restoring enqueue
    # order, so this group names its own members instead of slicing the list.
    view: dict[str, JsonValue] = {
        "tokens": local_tokens, "valid_tokens": valid_rows, "native_tokens": native_rows,
        "global_tokens": tokens, "heads": heads, "width": width, "pool_size": pool,
        "pool_topk": pool_topk, "output_width": output_width,
        "query_dtype": "bf16", "cache_dtype": quant.index_dtype,
        "score_mode": score_mode, "score_dtype": quant.index_dtype,
        "pool_row_bytes": pool_row_bytes, "row_shard_tp": divisor,
    }
    implementation: dict[str, JsonValue] = {"native_kind": "PoolKeyIndexer", "conditions": {
        "caller": IMPLEMENTATION,
        "native_core_schedule": "32_aic_wave_quant_mode_0_score_topk_expand",
        "row_shard": ("ascend_indexer_kpool_row_shard" if divisor > 1 else "replicated_query_plane"),
    }}
    coverage: dict[str, JsonValue] = {"kind": "native_caller_declared_wave_program"}
    declare_group(b.ops, key=b.prefix + ".pool_key_indexer", role="pool_key_indexer",
        family="pooled_indexer", members=group_ops, entries=(prepared,), anchor=gathered,
        view=view, implementation=implementation, source=_source_record(), coverage=coverage)
    return gathered
